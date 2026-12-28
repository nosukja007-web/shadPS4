// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <optional>
#include <tuple>

#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"

namespace Shader::Optimization {

// Returns the value that is added to the dword of the load at the given index, if any.
static std::optional<IR::U32> MatchAddend(const IR::Value& sum, const IR::Inst* load, u32 index) {
    const IR::Inst* const add = sum.TryInst();
    if (!add || add->GetOpcode() != IR::Opcode::IAdd32) {
        return std::nullopt;
    }
    const auto is_loaded_dword = [load, index](const IR::Value& value) {
        const IR::Inst* const inst = value.TryInst();
        if (!inst) {
            return false;
        }
        if (load->GetOpcode() == IR::Opcode::LoadSharedU32) {
            return inst == load;
        }
        return inst->GetOpcode() == IR::Opcode::CompositeExtractU32x2 &&
               inst->Arg(1).U32() == index && inst->Arg(0).TryInst() &&
               inst->Arg(0).Inst()->GetOpcode() == IR::Opcode::UnpackUint2x32 &&
               inst->Arg(0).Inst()->Arg(0).TryInst() == load;
    };
    if (is_loaded_dword(add->Arg(0)) && !is_loaded_dword(add->Arg(1))) {
        return IR::U32{add->Arg(1)};
    }
    if (is_loaded_dword(add->Arg(1)) && !is_loaded_dword(add->Arg(0))) {
        return IR::U32{add->Arg(0)};
    }
    return std::nullopt;
}

static bool LowerToAtomicAdd(IR::Block* block, IR::Inst& write, const IR::Inst* load) {
    const bool is_64 = write.GetOpcode() == IR::Opcode::WriteSharedU64;
    if (load->GetOpcode() != (is_64 ? IR::Opcode::LoadSharedU64 : IR::Opcode::LoadSharedU32) ||
        load->Arg(0) != write.Arg(0)) {
        return false;
    }
    const IR::U32 address{write.Arg(0)};
    IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(write)};
    if (!is_64) {
        const auto addend = MatchAddend(write.Arg(1), load, 0);
        if (!addend) {
            return false;
        }
        std::ignore = ir.SharedAtomicIAdd(address, *addend, false);
        return true;
    }
    const IR::Inst* const pack = write.Arg(1).TryInst();
    if (!pack || pack->GetOpcode() != IR::Opcode::PackUint2x32) {
        return false;
    }
    const IR::Inst* const vector = pack->Arg(0).TryInst();
    if (!vector || vector->GetOpcode() != IR::Opcode::CompositeConstructU32x2) {
        return false;
    }
    const auto low = MatchAddend(vector->Arg(0), load, 0);
    const auto high = MatchAddend(vector->Arg(1), load, 1);
    if (!low || !high) {
        return false;
    }
    std::ignore = ir.SharedAtomicIAdd(address, *low, false);
    std::ignore = ir.SharedAtomicIAdd(ir.IAdd(address, ir.Imm32(4U)), *high, false);
    return true;
}

// Lanes of a GCN wave run in lockstep, so shaders can accumulate into shared memory with plain
// reads and writes as long as the lanes of one step use different addresses. Host lanes can be on
// different steps and lose updates, use atomics instead.
void SharedMemoryAtomicPass(IR::Program& program) {
    if (program.info.hw_stage != HwStage::Compute) {
        return;
    }
    for (IR::Block* const block : program.blocks) {
        const IR::Inst* load{};
        for (IR::Inst& inst : block->Instructions()) {
            const IR::Opcode opcode = inst.GetOpcode();
            if (opcode == IR::Opcode::LoadSharedU32 || opcode == IR::Opcode::LoadSharedU64) {
                load = inst.Flags<bool>() ? nullptr : &inst;
            } else if (opcode == IR::Opcode::WriteSharedU32 ||
                       opcode == IR::Opcode::WriteSharedU64) {
                if (load && !inst.Flags<bool>() && LowerToAtomicAdd(block, inst, load)) {
                    inst.Invalidate();
                }
                load = nullptr;
            } else if (opcode == IR::Opcode::Barrier || opcode == IR::Opcode::WriteSharedU16 ||
                       (opcode >= IR::Opcode::SharedAtomicIAdd32 &&
                        opcode <= IR::Opcode::SharedAtomicCmpSwap64)) {
                load = nullptr;
            }
        }
    }
}

} // namespace Shader::Optimization
