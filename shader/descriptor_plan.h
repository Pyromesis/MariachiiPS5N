// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/compiler_interface.h"

#include <algorithm>
#include <cstring>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace mariachii::shader::descriptor {

// Pure, wave-invariant address recipes. Each node can only reference an
// earlier node. No host addresses, mutable bytecode or per-draw allocation.
enum class HandleOp : uint8_t {
    Literal, Uniform, Guest, Pair, High, Low, Extend, Add, Sub, Mul,
    And, Or, Xor, Shl, Shr, Less, Equal, Select
};
inline constexpr uint32_t kPlanTag = 0x4d444801;
inline constexpr uint32_t kNodes = 96;

inline bool IsPlan(std::span<const uint32_t> words) {
    return !words.empty() && words[0] == kPlanTag;
}

inline bool ScanPlan(std::span<const uint32_t> words, uint32_t* mask, uint32_t* sizes,
                     bool* uses_guest) {
    if (!IsPlan(words) || (words.size() & 1) == 0 || words.size() > 2*kNodes+1) return false;
    for (size_t i=1; i<words.size(); i+=2) {
        const auto op = HandleOp(words[i] & 255);
        if (op == HandleOp::Guest && uses_guest) *uses_guest = true;
        if (op != HandleOp::Uniform) continue;
        const uint32_t bank = words[i+1]>>16, offset = words[i+1]&65535;
        if (bank >= 18 || (offset & 3)) return false;
        if (mask) *mask |= 1u << bank;
        if (sizes) sizes[bank] = std::max(sizes[bank],(offset|15u)+1u);
    }
    return true;
}

template<class Uniform, class Guest>
uint32_t EvaluatePlan(std::span<const uint32_t> words, Uniform uniform, Guest guest) {
    if (!IsPlan(words) || (words.size() & 1) == 0 || words.size() > 2*kNodes+1) return 0;
    uint64_t values[kNodes+1];
    values[0] = 0;
    for (size_t i=1; i<words.size(); i+=2) {
        const auto key = words[i], data = words[i+1];
        const auto lhs = (key>>8)&255, rhs = (key>>16)&255, aux = key>>24;
        if (std::max({lhs,rhs,aux}) > i/2) return 0;
        const auto x = values[lhs], y = values[rhs];
        auto& out = values[i/2+1];
        switch (HandleOp(key&255)) {
        case HandleOp::Literal: out = data; break;
        case HandleOp::Uniform:
            if (data>>16 >= 18 || (data & 3)) return 0;
            out = uniform(data>>16,data&65535u); break;
        case HandleOp::Guest: {
            const auto va = (x+y+uint64_t(int64_t(int32_t(data)))) & 0xffffffffffull;
            out = ((va & 3) || va < 0x100000) ? 0u : guest(va);
            break;
        }
        case HandleOp::Pair: out = uint32_t(x) | (y << 32); break;
        case HandleOp::High: out = x >> 32; break;
        case HandleOp::Low: out = uint32_t(x); break;
        case HandleOp::Extend: out = uint64_t(int64_t(int32_t(x))); break;
        case HandleOp::Add: out = x+y; break;
        case HandleOp::Sub: out = x-y; break;
        case HandleOp::Mul: out = x*y; break;
        case HandleOp::And: out = x&y; break;
        case HandleOp::Or: out = x|y; break;
        case HandleOp::Xor: out = x^y; break;
        case HandleOp::Shl: out = x << (y&63); break;
        case HandleOp::Shr: out = x >> (y&63); break;
        case HandleOp::Less: out = x < y; break;
        case HandleOp::Equal: out = x == y; break;
        case HandleOp::Select: out = x ? y : values[aux]; break;
        default: return 0;
        }
        if (data == 32 && (key&255) >= uint32_t(HandleOp::Add)) out = uint32_t(out);
    }
    return uint32_t(values[words.size()/2]);
}

template<class Uniform, class Guest>
uint64_t EvaluatePlanAddress64(std::span<const uint32_t> words, Uniform uniform, Guest guest) {
    if (!IsPlan(words) || (words.size() & 1) == 0 || words.size() < 3 || words.size() > 2*kNodes+1)
        return 0;
    size_t root_idx = words.size() / 2;
    {
        const uint32_t rkey = words[2*root_idx - 1];
        const uint32_t rdata = words[2*root_idx];
        const uint32_t rrhs = (rkey >> 16) & 255u;
        if (HandleOp(rkey & 255u) == HandleOp::Low && rrhs == 0u && rdata == 0u) {
            root_idx = (rkey >> 8) & 255u;
        }
    }
    if (root_idx < 1 || root_idx > words.size() / 2) return 0;
    if (HandleOp(words[2*root_idx - 1] & 255u) != HandleOp::Guest) return 0;
    uint64_t values[kNodes+1];
    values[0] = 0;
    for (size_t i=1; i<=2*root_idx-1; i+=2) {
        const auto key = words[i], data = words[i+1];
        const auto lhs = (key>>8)&255, rhs = (key>>16)&255, aux = key>>24;
        if (std::max({lhs,rhs,aux}) > i/2) return 0;
        const auto x = values[lhs], y = values[rhs];
        if (i/2 + 1 == root_idx) {
            const uint64_t va = (x + y + uint64_t(int64_t(int32_t(data)))) & 0xffffffffffull;
            return ((va & 3u) || va < 0x100000ull) ? 0ull : va;
        }
        auto& out = values[i/2+1];
        switch (HandleOp(key&255)) {
        case HandleOp::Literal: out = data; break;
        case HandleOp::Uniform:
            if (data>>16 >= 18 || (data & 3)) return 0;
            out = uniform(data>>16,data&65535u); break;
        case HandleOp::Guest: {
            const auto va = (x+y+uint64_t(int64_t(int32_t(data)))) & 0xffffffffffull;
            out = ((va & 3) || va < 0x100000) ? 0u : guest(va);
            break;
        }
        case HandleOp::Pair: out = uint32_t(x) | (y << 32); break;
        case HandleOp::High: out = x >> 32; break;
        case HandleOp::Low: out = uint32_t(x); break;
        case HandleOp::Extend: out = uint64_t(int64_t(int32_t(x))); break;
        case HandleOp::Add: out = x+y; break;
        case HandleOp::Sub: out = x-y; break;
        case HandleOp::Mul: out = x*y; break;
        case HandleOp::And: out = x&y; break;
        case HandleOp::Or: out = x|y; break;
        case HandleOp::Xor: out = x^y; break;
        case HandleOp::Shl: out = x << (y&63); break;
        case HandleOp::Shr: out = x >> (y&63); break;
        case HandleOp::Less: out = x < y; break;
        case HandleOp::Equal: out = x == y; break;
        case HandleOp::Select: out = x ? y : values[aux]; break;
        default: return 0;
        }
        if (data == 32 && (key&255) >= uint32_t(HandleOp::Add)) out = uint32_t(out);
    }
    return 0;
}

// Old cache records use the reference interpreter until their backend
// retires. A malformed native record must never reach that interpreter.
inline void Scan(const std::vector<uint32_t>& code, uint32_t* mask, uint32_t* sizes, bool* uses_guest) {
    if (IsPlan(code)) ScanPlan(code,mask,sizes,uses_guest);
    else ScanSwitch2HandleProgramCbufs(code,mask,sizes,uses_guest);
}

using Reader = uint32_t (*)(uint32_t,uint32_t,void*);

template<class Translate>
uint32_t Resolve(const std::vector<uint32_t>& code, Reader uniform, Reader storage,
                 void* context, uint32_t element, const uint8_t* memory, Translate translate) {
    if (!IsPlan(code)) return EvalSwitch2HandleProgram(code,uniform,storage,context,element);
    return EvaluatePlan(code,[&](uint32_t bank, uint32_t off) { return uniform(bank,off,context); },
        [&](uint64_t address) -> uint32_t {
            const uint64_t cpu = translate(address);
            if (!memory || (cpu & 3) || cpu < 0x100000 || cpu >= 0x4000000000ull) return 0;
            uint32_t result;
            std::memcpy(&result,memory+cpu,sizeof(result));
            return result;
        });
}

template<class Translate>
uint64_t ResolveAddress64(const std::vector<uint32_t>& code, Reader uniform,
                          void* context, const uint8_t* memory, Translate translate) {
    if (!IsPlan(code)) return 0ull;
    return EvaluatePlanAddress64(code,[&](uint32_t bank, uint32_t off) { return uniform(bank,off,context); },
        [&](uint64_t address) -> uint32_t {
            const uint64_t cpu = translate(address);
            if (!memory || (cpu & 3) || cpu < 0x100000 || cpu >= 0x4000000000ull) return 0;
            uint32_t result;
            std::memcpy(&result,memory+cpu,sizeof(result));
            return result;
        });
}

} // namespace mariachii::shader::descriptor
