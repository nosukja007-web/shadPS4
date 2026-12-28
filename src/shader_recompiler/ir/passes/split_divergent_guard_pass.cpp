// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <optional>

#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/breadth_first_search.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"

namespace Shader::Optimization {

using NodeType = IR::AbstractSyntaxNode::Type;

static constexpr u32 GcnSubgroupSize = 64;

static bool IsDivergent(const IR::U1& cond) {
    if (cond.IsImmediate()) {
        return false;
    }
    return IR::BreadthFirstSearch(cond.Inst(), [](const IR::Inst* inst) -> std::optional<bool> {
               if (inst->GetOpcode() == IR::Opcode::GetAttributeU32 &&
                   inst->Arg(0).Attribute() == IR::Attribute::LocalInvocationId) {
                   return true;
               }
               return std::nullopt;
           })
        .value_or(false);
}

static bool IsSharedRead(const IR::Inst& inst) {
    const IR::Opcode opcode = inst.GetOpcode();
    return opcode >= IR::Opcode::LoadSharedU16 && opcode <= IR::Opcode::LoadSharedU64;
}

static bool IsSharedWrite(const IR::Inst& inst) {
    const IR::Opcode opcode = inst.GetOpcode();
    if (opcode >= IR::Opcode::SharedAtomicIAdd32 && opcode <= IR::Opcode::SharedAtomicCmpSwap64) {
        return !inst.Flags<bool>();
    }
    return opcode >= IR::Opcode::WriteSharedU16 && opcode <= IR::Opcode::WriteSharedU64;
}

static bool IsFixedReadLane(const IR::Inst& inst) {
    return inst.GetOpcode() == IR::Opcode::ReadLane && inst.Arg(1).IsImmediate();
}

// Instructions that every lane can run speculatively.
static bool IsPureAlu(const IR::Inst& inst) {
    const IR::Opcode opcode = inst.GetOpcode();
    return opcode == IR::Opcode::Void ||
           (opcode >= IR::Opcode::CompositeConstructU32x2 && opcode < IR::Opcode::ImageSampleRaw);
}

static bool IsRegisterWrite(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::SetScalarRegister:
    case IR::Opcode::SetVectorRegister:
    case IR::Opcode::SetVirtualRegister:
    case IR::Opcode::SetGotoVariable:
    case IR::Opcode::SetScc:
    case IR::Opcode::SetExec:
    case IR::Opcode::SetVcc:
    case IR::Opcode::SetVccLo:
    case IR::Opcode::SetVccHi:
    case IR::Opcode::SetM0:
        return true;
    default:
        return false;
    }
}

static bool CanCrossBlocks(const IR::Inst& inst) {
    switch (inst.Type()) {
    case IR::Type::Void:
    case IR::Type::U1:
    case IR::Type::U32:
    case IR::Type::U32x2:
    case IR::Type::U32x3:
    case IR::Type::U32x4:
    case IR::Type::U64:
    case IR::Type::F32:
        return true;
    default:
        return std::ranges::all_of(inst.Uses(), [&inst](const IR::Use& use) {
            return use.user->GetParent() == inst.GetParent();
        });
    }
}

struct SharedAccess {
    bool read{};
    bool write{};

    void Add(const IR::Block& block) {
        for (const IR::Inst& inst : block) {
            read |= IsSharedRead(inst);
            write |= IsSharedWrite(inst);
        }
    }

    [[nodiscard]] bool NeedsBarrier(const SharedAccess& later) const {
        return (write && (later.read || later.write)) || (read && later.write);
    }
};

class GuardSplitter {
public:
    explicit GuardSplitter(IR::Program& program, Pools& pools_, bool split_barriers_,
                           bool split_lanes_)
        : list{program.syntax_list}, pools{pools_}, split_barriers{split_barriers_},
          split_lanes{split_lanes_} {}

    void Run() {
        u32 depth{};
        IR::Block* header{};
        for (size_t index = 0; index < list.size(); ++index) {
            const IR::AbstractSyntaxNode node = list[index];
            switch (node.type) {
            case NodeType::Block:
                header = node.data.block;
                break;
            case NodeType::If:
                if (depth == 0 && IsDivergent(node.data.if_node.cond)) {
                    if (const size_t end = FindGuardEnd(index)) {
                        SplitGuard(index, end, header);
                    }
                }
                ++depth;
                break;
            case NodeType::Loop:
                ++depth;
                break;
            case NodeType::EndIf:
            case NodeType::Repeat:
                --depth;
                break;
            default:
                break;
            }
        }
    }

private:
    // Returns the index of the EndIf node of the guard, or zero when it can't be split.
    size_t FindGuardEnd(size_t if_index) const {
        u32 depth{};
        for (size_t index = if_index + 1; index < list.size(); ++index) {
            switch (list[index].type) {
            case NodeType::If:
            case NodeType::Loop:
                ++depth;
                break;
            case NodeType::Repeat:
                --depth;
                break;
            case NodeType::EndIf:
                if (depth-- == 0) {
                    return index;
                }
                break;
            case NodeType::Return:
            case NodeType::Unreachable:
                return 0;
            case NodeType::Block:
                if (!std::ranges::all_of(list[index].data.block->Instructions(), CanCrossBlocks)) {
                    return 0;
                }
                break;
            default:
                break;
            }
        }
        return 0;
    }

    void SplitGuard(size_t if_index, size_t end, IR::Block* header) {
        u32 depth{};
        SharedAccess pending{};
        for (size_t index = if_index + 1; index < end; ++index) {
            const IR::AbstractSyntaxNode node = list[index];
            switch (node.type) {
            case NodeType::If:
            case NodeType::Loop:
                ++depth;
                continue;
            case NodeType::EndIf:
            case NodeType::Repeat:
                --depth;
                continue;
            case NodeType::Block:
                break;
            default:
                continue;
            }
            IR::Block* const block = node.data.block;
            if (depth != 0) {
                pending.Add(*block);
                continue;
            }

            const NodeType prev_type = list[index - 1].type;
            const bool is_merge = prev_type == NodeType::EndIf || prev_type == NodeType::Repeat;
            const bool is_loop_header = list[index + 1].type == NodeType::Loop;
            if (is_loop_header) {
                pending.Add(*block);
                continue;
            }

            auto first = block->end();
            auto last = block->end();
            if (split_lanes) {
                first = std::ranges::find_if(block->Instructions(), IsFixedReadLane);
                last = first;
                for (auto it = first; it != block->end(); ++it) {
                    if (IsFixedReadLane(*it)) {
                        last = std::next(it);
                    } else if (!IsPureAlu(*it) && !IsRegisterWrite(*it)) {
                        break;
                    }
                }
            }
            if (split_barriers && is_merge) {
                SharedAccess later{};
                for (size_t i = index; i < end; ++i) {
                    if (list[i].type == NodeType::Block) {
                        later.Add(*list[i].data.block);
                    }
                }
                if (pending.NeedsBarrier(later)) {
                    pending = {};
                    header = Split(index, block->begin(), block->begin(), header, end);
                    end += NumNewNodes;
                    // Continue with the instructions that were moved to the new body.
                    index += NumNewNodes - 1;
                    continue;
                }
            }
            if (first == block->end()) {
                pending.Add(*block);
                continue;
            }
            header = Split(index, first, last, header, end);
            pending.Add(*block);
            end += NumNewNodes;
            index += NumNewNodes - 1;
        }
    }

    // Closes the guard before first, runs [first, last) on every lane and opens it again.
    // Returns the block that holds the reopened guard.
    IR::Block* Split(size_t index, IR::Block::iterator first, IR::Block::iterator last,
                     IR::Block* header, size_t end) {
        IR::Block* const block = list[index].data.block;
        IR::Block* const common = pools.block_pool.Create(pools.inst_pool);
        IR::Block* const body = pools.block_pool.Create(pools.inst_pool);
        MoveInstructions(*block, *common, first, last);
        // The lanes outside of the guard must keep their registers.
        for (auto it = common->begin(); it != common->end();) {
            const auto inst = it++;
            if (IsRegisterWrite(*inst)) {
                MoveInstructions(*common, *body, inst, it);
            }
        }
        MoveInstructions(*block, *body, last, block->end());

        const size_t if_index = FindOpenGuard(index);
        const IR::U1 cond = list[if_index].data.if_node.cond;
        IR::Block* const merge = list[if_index].data.if_node.merge;

        body->imm_successors = std::move(block->imm_successors);
        block->imm_successors.clear();
        for (IR::Block* const successor : body->imm_successors) {
            std::ranges::replace(successor->imm_predecessors, block, body);
        }
        std::ranges::replace(header->imm_successors, merge, common);
        std::ranges::replace(merge->imm_predecessors, header, common);
        common->imm_predecessors.push_back(header);
        block->AddBranch(common);
        common->AddBranch(body);
        common->imm_successors.push_back(merge);

        list[if_index].data.if_node.merge = common;
        ASSERT(list[end].data.end_if.merge == merge);

        std::array<IR::AbstractSyntaxNode, NumNewNodes> nodes{};
        nodes[0].type = NodeType::EndIf;
        nodes[0].data.end_if.merge = common;
        nodes[1].type = NodeType::Block;
        nodes[1].data.block = common;
        nodes[2].type = NodeType::If;
        nodes[2].data.if_node = {.cond = cond, .body = body, .merge = merge};
        nodes[3].type = NodeType::Block;
        nodes[3].data.block = body;
        list.insert(list.begin() + index + 1, nodes.begin(), nodes.end());
        return common;
    }

    size_t FindOpenGuard(size_t index) const {
        u32 depth{};
        while (index-- > 0) {
            switch (list[index].type) {
            case NodeType::EndIf:
            case NodeType::Repeat:
                ++depth;
                break;
            case NodeType::If:
            case NodeType::Loop:
                if (depth-- == 0) {
                    return index;
                }
                break;
            default:
                break;
            }
        }
        UNREACHABLE();
    }

    static void MoveInstructions(IR::Block& from, IR::Block& to, IR::Block::iterator first,
                                 IR::Block::iterator last) {
        for (auto it = first; it != last; ++it) {
            it->SetParent(&to);
        }
        to.Instructions().splice(to.end(), from.Instructions(), first, last);
    }

    static constexpr size_t NumNewNodes = 4;

    IR::AbstractSyntaxList& list;
    Pools& pools;
    bool split_barriers;
    bool split_lanes;
};

// A wave whose lanes run in lockstep can exchange data between them inside of a branch that only
// some of the lanes take, usually to skip the ones outside of the screen. The host needs barriers
// for that, and those are only valid when every invocation reaches them. Split such branches at
// the points where lanes communicate, so that all invocations go through them.
void SplitDivergentGuardPass(IR::Program& program, Pools& pools, const RuntimeInfo& runtime_info,
                             const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute) {
        return;
    }
    const auto& cs_info = runtime_info.hw.cs;
    const u32 threadgroup_size =
        cs_info.workgroup_size[0] * cs_info.workgroup_size[1] * cs_info.workgroup_size[2];
    if (threadgroup_size != GcnSubgroupSize) {
        return;
    }
    const bool split_barriers = profile.needs_lds_barriers && cs_info.shared_memory_size != 0;
    const bool split_lanes = profile.subgroup_size < GcnSubgroupSize;
    if (!split_barriers && !split_lanes) {
        return;
    }
    GuardSplitter{program, pools, split_barriers, split_lanes}.Run();
}

} // namespace Shader::Optimization
