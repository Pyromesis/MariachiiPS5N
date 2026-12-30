// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/compiler_interface.h"

#include <array>
#include <bit>
#include <cstring>

namespace mariachii::shader::native {

// Bit positions are relative to the little-endian instruction. Scheduling
// fields are decoded separately and never participate in ALU identities.
struct Instruction {
    uint32_t words[4]{};

    template<unsigned pos, unsigned length>
    constexpr uint32_t U() const {
        static_assert(length && length <= 32 && pos+length <= 128);
        constexpr unsigned index = pos/32, shift = pos%32;
        uint32_t v = words[index] >> shift;
        if constexpr (shift+length > 32) v |= words[index+1] << (32-shift);
        return v & (UINT32_MAX >> (32-length));
    }
    template<unsigned pos, unsigned length>
    constexpr int32_t I() const {
        return int32_t(U<pos,length>() << (32-length)) >> (32-length);
    }
    template<unsigned pos>
    constexpr bool Bit() const { return U<pos,1>() != 0; }

    uint32_t Opcode() const { return U<0,12>(); }
    uint32_t Alu() const { return U<0,9>(); }
    uint32_t Form() const { return U<9,3>(); }
    uint32_t Guard() const { return U<12,4>(); }
    uint32_t D() const { return U<16,8>(); }
    uint32_t A() const { return U<24,8>(); }
    uint32_t B() const { return U<32,8>(); }
    uint32_t C() const { return U<64,8>(); }
    uint32_t Bank() const { return U<54,5>(); }
    uint32_t Offset() const { return U<38,16>(); }
    bool Reversed() const { return Form() == 2 || Form() == 3 || Form() == 7; }
    bool BranchAlways() const { return Guard() == 7 && U<87,4>() == 7 && !Bit<84>(); }

    struct Control {
        unsigned stall, wait, reuse, read, write;
        bool yield;
    };
    Control Schedule() const {
        return {U<105,4>(), U<116,6>(), U<122,4>(), U<113,3>(), U<110,3>(), !Bit<109>()};
    }
};
static_assert(sizeof(Instruction) == 16);

// A readable callback may shorten the mapped range, even in the middle
// of the instruction being fetched. Never speculatively copy a whole page.
class Fetch {
public:
    using Readable = bool (*)(size_t offset, size_t size, void* user);
    explicit Fetch(ProgramView program, Readable readable = nullptr, void* user = nullptr)
        : view_(program), readable_(readable), user_(user) {}
    bool Read(size_t offset, void* dst, size_t n) const {
        if (!view_.Contains(offset,n) || (readable_ && !readable_(offset,n,user_))) return false;
        std::memcpy(dst,view_.bytes+offset,n);
        return true;
    }
    bool Get(size_t pc, Instruction& opcode) const {
        return !(pc & 15) && Read(pc,&opcode,sizeof(opcode));
    }
    const ProgramView& View() const { return view_; }
private:
    ProgramView view_;
    Readable readable_;
    void* user_;
};

} // namespace mariachii::shader::native
