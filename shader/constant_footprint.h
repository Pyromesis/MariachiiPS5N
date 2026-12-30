// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace mariachii::shader {

enum class ConstantIrOp : uint8_t {
    Other = 0,
    UMin32,
    BitwiseAnd32,
    ShiftLeftLogical32,
    IAdd32,
    GetCbufU8,
    GetCbufS8,
    GetCbufU16,
    GetCbufS16,
    GetCbufU32,
    GetCbufF32,
    GetCbufU32x2,
};

struct ConstantIrInst;

struct ConstantIrValue {
    bool is_imm = true;
    uint32_t imm = 0;
    const ConstantIrInst* inst = nullptr;

    constexpr ConstantIrValue() noexcept = default;
    constexpr explicit ConstantIrValue(uint32_t v) noexcept : is_imm(true), imm(v) {}
    constexpr explicit ConstantIrValue(const ConstantIrInst* i) noexcept : is_imm(false), inst(i) {}

    constexpr bool IsImmediate() const noexcept { return is_imm; }
    constexpr uint32_t U32() const noexcept { return imm; }
    constexpr const ConstantIrInst* InstRecursive() const noexcept { return inst; }
};

struct ConstantIrInst {
    ConstantIrOp op = ConstantIrOp::Other;
    std::array<ConstantIrValue, 2> args{};

    constexpr explicit ConstantIrInst(ConstantIrOp o = ConstantIrOp::Other) noexcept : op(o) {}
    constexpr void SetArg(size_t idx, ConstantIrValue v) noexcept { args[idx] = v; }
    constexpr ConstantIrOp GetOpcode() const noexcept { return op; }
    constexpr ConstantIrValue Arg(size_t idx) const noexcept { return args[idx]; }
};

// Bound the byte ranges of graphics constants before the backend rewrites IR.
// The compiled shader and descriptor layout stay unchanged.
struct ConstantFootprint {
    static constexpr uint32_t kFull = 65536u;
    std::array<uint32_t, 18> ends{};
    bool indirect = false;

    // Only follow expressions with an immediate operand. No control-flow or
    // input assumptions, and no narrowing across signed arithmetic or wrap.
    static uint32_t MaxOffset(ConstantIrValue value, unsigned depth = 0) {
        using Op = ConstantIrOp;
        if (value.IsImmediate()) return std::min(value.U32(), kFull);
        if (depth == 8) return kFull;
        const auto* inst = value.InstRecursive();
        if (!inst) return kFull;
        const auto op = inst->GetOpcode();
        if (op != Op::UMin32 && op != Op::BitwiseAnd32 &&
            op != Op::ShiftLeftLogical32 && op != Op::IAdd32) return kFull;
        auto lhs = inst->Arg(0);
        auto rhs = inst->Arg(1);
        if (!rhs.IsImmediate() && op != Op::ShiftLeftLogical32) std::swap(lhs, rhs);
        if (!rhs.IsImmediate()) return kFull;
        const auto imm = rhs.U32();
        if (op == Op::UMin32 || op == Op::BitwiseAnd32) return std::min(imm, kFull);
        const uint32_t x = MaxOffset(lhs, depth + 1);
        if (op == Op::ShiftLeftLogical32)
            return imm < 16 && x < (kFull >> imm) ? x << imm : kFull;
        return imm < kFull - x ? x + imm : kFull;
    }

    template <typename Inst>
    void Observe(const Inst& inst) {
        if constexpr (std::is_same_v<Inst, ConstantIrInst>) {
            using Op = ConstantIrOp;
            unsigned width;
            switch (inst.GetOpcode()) {
            case Op::GetCbufU8: case Op::GetCbufS8: width = 1; break;
            case Op::GetCbufU16: case Op::GetCbufS16: width = 2; break;
            case Op::GetCbufU32: case Op::GetCbufF32: width = 4; break;
            case Op::GetCbufU32x2: width = 8; break;
            default: return;
            }
            const auto bank = inst.Arg(0);
            if (!bank.IsImmediate() || bank.U32() >= ends.size()) {
                indirect = true;
                return;
            }
            auto& end = ends[bank.U32()];
            if (end == kFull) return;
            // Some profiles read a complete uvec4 even for one scalar.
            const uint32_t upper = MaxOffset(inst.Arg(1));
            end = std::max(end, std::min(kFull, (upper + width + 15u) & ~15u));
        } else {
            (void)inst;
        }
    }

    uint32_t Narrow(uint32_t bank, uint32_t original) const {
        if (original != kFull || indirect || bank >= ends.size() || !ends[bank]) return original;
        return ends[bank];
    }
};

} // namespace mariachii::shader
