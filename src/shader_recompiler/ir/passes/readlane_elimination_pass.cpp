// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <unordered_map>
#include <unordered_set>
#include <queue>
#include "shader_recompiler/ir/program.h"

namespace Shader::Optimization {

static IR::Inst* SearchChain(IR::Inst* inst, u32 lane) {
    while (inst->GetOpcode() == IR::Opcode::WriteLane) {
        if (inst->Arg(2).U32() == lane) {
            // We found a possible write lane source, return it.
            return inst;
        }
        inst = inst->Arg(0).Inst();
    }
    return inst;
}

/// Maps an instruction to the value it holds in a single lane.
using LaneMap = std::unordered_map<IR::Inst*, IR::Value>;

/// Returns the previous register value if the instruction may be an indexed register write.
/// Those are emitted as a select on every register that could be the target.
static IR::Inst* GetIndexedWriteBase(IR::Inst* inst) {
    if (inst->GetOpcode() != IR::Opcode::SelectU32 || inst->Arg(2).IsImmediate()) {
        return nullptr;
    }
    return inst->Arg(2).Inst();
}

static bool HasWriteLane(IR::Inst* inst, u32 lane) {
    // Breadth-first search over the phis and indexed writes that merge the register
    std::unordered_set<IR::Inst*> visited;
    std::queue<IR::Inst*> queue;
    queue.push(inst);
    const auto enqueue = [&](IR::Inst* inst) {
        if (visited.insert(inst).second) {
            queue.push(inst);
        }
    };

    while (!queue.empty()) {
        IR::Inst* inst{queue.front()};
        queue.pop();

        if (inst = SearchChain(inst, lane); inst->GetOpcode() == IR::Opcode::WriteLane) {
            return true;
        }
        if (IR::Inst* const base = GetIndexedWriteBase(inst)) {
            enqueue(base);
            continue;
        }
        if (inst->GetOpcode() != IR::Opcode::Phi) {
            continue;
        }
        for (size_t arg = inst->NumArgs(); arg--;) {
            if (const auto arg_value{inst->Arg(arg)}; !arg_value.IsImmediate()) {
                enqueue(arg_value.Inst());
            }
        }
    }
    return false;
}

static IR::Value GetRealValue(LaneMap& lane_map, IR::Inst* inst, u32 lane) {
    // If this is a WriteLane op search the chain for a possible candidate.
    if (inst = SearchChain(inst, lane); inst->GetOpcode() == IR::Opcode::WriteLane) {
        return inst->Arg(1);
    }

    // If this is a phi, duplicate it and populate its arguments with real values.
    if (inst->GetOpcode() == IR::Opcode::Phi) {
        // We are in a phi cycle, use the already duplicated phi.
        const auto [it, is_new_phi] = lane_map.try_emplace(inst);
        if (!is_new_phi) {
            return it->second;
        }

        // Create new phi and insert it right before the old one.
        const auto insert_point = IR::Block::InstructionList::s_iterator_to(*inst);
        IR::Block* block = inst->GetParent();
        IR::Inst* const new_phi{&*block->PrependNewInst(insert_point, IR::Opcode::Phi)};
        new_phi->SetFlags(IR::Type::U32);
        it->second = IR::Value{new_phi};

        // Gather all arguments.
        boost::container::small_vector<IR::Value, 5> phi_args;
        for (size_t arg_index = 0; arg_index < inst->NumArgs(); arg_index++) {
            IR::Value arg = inst->Arg(arg_index);
            if (!arg.IsImmediate()) {
                arg = GetRealValue(lane_map, arg.Inst(), lane);
            }
            phi_args.push_back(arg);
        }
        for (size_t arg_index = 0; arg_index < inst->NumArgs(); arg_index++) {
            new_phi->AddPhiOperand(inst->PhiBlock(arg_index), phi_args[arg_index]);
        }
        return IR::Value{new_phi};
    }
    if (inst->GetOpcode() == IR::Opcode::UndefU32) {
        return IR::Value{inst};
    }
    // An indexed write never targets a register that holds spilled scalars, look through it.
    if (IR::Inst* const base = GetIndexedWriteBase(inst); base && HasWriteLane(base, lane)) {
        return GetRealValue(lane_map, base, lane);
    }
    // The register held a regular vector value on this path, read the lane where it is defined.
    const auto [it, is_new] = lane_map.try_emplace(inst);
    if (is_new) {
        const auto insert_point = std::next(IR::Block::InstructionList::s_iterator_to(*inst));
        it->second = IR::Value{&*inst->GetParent()->PrependNewInst(
            insert_point, IR::Opcode::ReadLane, {IR::Value{inst}, IR::Value{lane}})};
    }
    return it->second;
}

void ReadLaneEliminationPass(IR::Program& program) {
    // Shared by all reads of a lane, so that equal reads resolve to the same phis.
    std::unordered_map<u32, LaneMap> lane_maps;
    std::vector<IR::Inst*> worklist;
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() != IR::Opcode::ReadLane) {
                continue;
            }
            if (!inst.Arg(1).IsImmediate()) {
                continue;
            }

            const u32 lane = inst.Arg(1).U32();
            IR::Inst* prod = inst.Arg(0).Inst();
            IR::Value replacement{};

            // Check simple case of no control flow and phis
            if (prod = SearchChain(prod, lane); prod->GetOpcode() == IR::Opcode::WriteLane) {
                replacement = prod->Arg(1);
            } else if (HasWriteLane(prod, lane)) {
                replacement = GetRealValue(lane_maps[lane], prod, lane);
            } else {
                // The skipped writes are to other lanes, read the register from before them.
                inst.SetArg(0, IR::Value{prod});
            }
            if (replacement.IsEmpty()) {
                continue;
            }

            for (auto& [user, operand] : inst.Uses()) {
                if (user->GetOpcode() == IR::Opcode::Phi) {
                    worklist.push_back(user);
                }
            }
            inst.ReplaceUsesWith(replacement);
        }
    }
    for (const auto& [lane, lane_map] : lane_maps) {
        for (const auto& [_, value] : lane_map) {
            if (value.Inst()->GetOpcode() == IR::Opcode::Phi) {
                worklist.push_back(value.Inst());
            }
        }
    }
    // Attempt to resolve phis that have become trivial
    while (!worklist.empty()) {
        IR::Inst* phi = worklist.back();
        worklist.pop_back();

        if (phi->GetOpcode() == IR::Opcode::Void) {
            continue;
        }

        IR::Value same;
        bool non_trivial = false;
        for (size_t i = 0; i < phi->NumArgs(); ++i) {
            const IR::Value op{phi->Arg(i)};
            if (op == same || op == IR::Value{phi}) {
                // Unique value or self-reference
                continue;
            }
            if (!same.IsEmpty()) {
                // The phi merges at least two values: not trivial
                non_trivial = true;
                break;
            }
            same = op;
        }
        if (non_trivial) {
            continue;
        }

        IR::Block* block = phi->GetParent();
        ASSERT(!same.IsEmpty());

        // Add phi users to worklist since they may have become trivial
        for (const auto& [user, operand] : phi->Uses()) {
            if (user->GetOpcode() == IR::Opcode::Phi && user != phi) {
                worklist.push_back(user);
            }
        }
        phi->ReplaceUsesWithAndRemove(same);
        auto it = IR::Block::InstructionList::s_iterator_to(*phi);
        block->Instructions().erase(it);
    }
}

} // namespace Shader::Optimization
