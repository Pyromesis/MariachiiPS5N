// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/heap_access.h"
#include "shader/compiler_interface.h"
#include "shader/descriptor_plan.h"
#define SPV_ENABLE_UTILITY_CODE
#include <spirv/unified1/spirv.hpp11>

#include <algorithm>
#include <bitset>
#include <vector>

namespace mariachii::shader {

bool TicAccessPlan::Record(uint8_t source, uint8_t stage, std::vector<uint32_t> program) {
    unsigned i = 0;
    while (i < count && sources[i] != source) ++i;
    if (i == kMaxSources) return false;
    if (i == count) sources[count++] = source;
    if (Whole(i)) return true;
    if (program.empty() || reads.size() >= 64) {
        whole_mask |= static_cast<uint8_t>(1u << i);
        std::erase_if(reads, [source](const Read& r) { return r.source == source; });
        return true;
    }
    for (const auto& r : reads)
        if (r.source == source && r.stage == stage && r.program == program) return true;
    reads.push_back({source, stage, std::move(program)});
    return true;
}

bool TicAccessPlan::Append(const TicAccessPlan& other) {
    complete = false;
    if (!other.complete) return false;
    for (unsigned i = 0; i < other.count; ++i)
        if (other.Whole(i) && !Record(other.sources[i], 0, {})) return false;
    for (const auto& r : other.reads)
        if (!Record(r.source, r.stage, r.program)) return false;
    complete = true;
    return true;
}

namespace {
using Op = spv::Op;
using Words = std::span<const uint32_t>;

// One bit per relevant SSA definition. A Boolean is a lane's branch choice.
// For integer handle values the bit means "may have come from outside the
// read-only storage buffers". Unknown predicates fork both ways. Only a
// reachable use of an unknown handle defeats the proof, so reused registers
// on opposite branches do not pull in every texture in the address space.
constexpr unsigned kBits = 768;
constexpr uint16_t kNoBit = UINT16_MAX;
constexpr uint16_t kFalse = 0, kTrue = 1;
using State = std::bitset<kBits>;
struct Id {
    uint32_t at = 0;
    uint16_t bit = kNoBit, block = UINT16_MAX;
    uint16_t set = UINT16_MAX, binding = UINT16_MAX;
    uint8_t stride = 0;
    bool predicate = false, offset_zero = false, recorded = false;
};
struct Phi { uint16_t predecessor, dst, src; };
struct Step { Op op; uint16_t dst, a, b, c; };
struct Block {
    State defined, uses, in, out, sinks;
    uint16_t target[2]{UINT16_MAX, UINT16_MAX};
    uint16_t cond = kTrue;
    std::vector<Phi> phi;
    std::vector<Step> steps;
    std::vector<State> visited;
};

class Proof {
public:
    Proof(Words code, std::span<const DescriptorBindingSpec> slots, uint32_t stage, uint32_t set)
        : words(code), bindings(slots), stage_mask(stage), local_set(set), ids(words[3]) {}

    TicAccessPlan Run() {
        if (!Index() || !Slice()) return {};
        if (!needed.empty() && (has_switch || !Build() || !Propagate())) return {};
        plan.complete = true;
        return std::move(plan);
    }

private:
    Words words;
    std::span<const DescriptorBindingSpec> bindings;
    uint32_t stage_mask, local_set;
    std::vector<Id> ids;
    std::vector<Block> blocks;
    std::vector<uint32_t> needed;
    TicAccessPlan plan{};
    bool has_switch = false;

    static Op Code(Words w) { return w.empty() ? Op::OpNop : static_cast<Op>(w[0] & 65535u); }
    Words At(uint32_t i) const { return words.subspan(i, words[i] >> 16u); }
    Words Def(uint32_t id) const {
        return id < ids.size() && ids[id].at ? At(ids[id].at) : Words{};
    }
    bool Const(uint32_t id, uint32_t value) const {
        const auto w = Def(id);
        return w.size() == 4 && Code(w) == Op::OpConstant && w[3] == value;
    }

    bool Index() {
        bool function = false, end = false;
        for (uint32_t i = 5; i < words.size();) {
            const uint32_t n = words[i] >> 16u;
            if (!n || n > words.size() - i) return false;
            const auto w = At(i);
            const Op op = Code(w);
            if (op == Op::OpFunction) {
                if (function) return false;
                function = true;
            }
            if (op == Op::OpFunctionEnd) end = true;
            // Direct source proofs visit every arm. Path-sensitive proofs
            // currently model at most two successors per block.
            if (op == Op::OpSwitch) has_switch = true;
            if (op == Op::OpGroupDecorate || op == Op::OpFunctionCall ||
                op == Op::OpDecorateId) return false;
            if (op == Op::OpDecorate && n >= 4 && (w[2] == 33u || w[2] == 34u)) {
                if (w[1] >= ids.size() || w[3] >= UINT16_MAX) return false;
                auto& x = ids[w[1]];
                (w[2] == 33u ? x.binding : x.set) = static_cast<uint16_t>(w[3]);
            }
            if (op == Op::OpDecorate && n == 4 && w[2] == 6u && w[3] < 256) {
                if (w[1] >= ids.size()) return false;
                ids[w[1]].stride = static_cast<uint8_t>(w[3]);
            }
            if (op == Op::OpMemberDecorate && n == 5 && w[2] == 0 && w[3] == 35u && !w[4]) {
                if (w[1] >= ids.size()) return false;
                ids[w[1]].offset_zero = true;
            }
            bool result = false, typed = false;
            spv::HasResultAndType(op, &result, &typed);
            if (result) {
                const unsigned p = typed ? 2u : 1u;
                if (p >= n || w[p] >= ids.size() || !w[p] || ids[w[p]].at) return false;
                auto& id = ids[w[p]];
                id.at = i;
                if (op == Op::OpLabel) {
                    if (!function || end || blocks.size() >= 1024) return false;
                    id.block = static_cast<uint16_t>(blocks.size());
                    blocks.emplace_back();
                }
            }
            i += n;
        }
        return function && end && !blocks.empty();
    }

    bool Need(uint32_t value, bool predicate) {
        if (value >= ids.size() || !ids[value].at) return false;
        auto& x = ids[value];
        if (x.bit != kNoBit) return x.predicate == predicate;
        const auto op = Code(At(x.at));
        x.predicate = predicate;
        if (predicate && (op == Op::OpConstantTrue || op == Op::OpConstantFalse)) {
            x.bit = op == Op::OpConstantTrue ? kTrue : kFalse;
        } else if (!predicate && Const(value, 0)) {
            x.bit = kFalse;
        } else {
            if (needed.size() + 2 >= kBits || x.at < ids[entry_label].at) return false;
            x.bit = static_cast<uint16_t>(needed.size() + 2);
            needed.push_back(value);
        }
        return true;
    }
    uint32_t entry_label = 0;

    // A selected handle always contributes slot zero as well. The other
    // candidate must be the low twenty bits of a single 32-bit word.
    bool Sink(Block& block, uint32_t index) {
        if (Const(index, 0)) return true;
        auto m = Def(index);
        if (Code(m) == Op::OpSelect && m.size() == 6 && Const(m[5], 0)) m = Def(m[4]);
        if (Code(m) != Op::OpBitwiseAnd || m.size() != 5 || !Const(m[4], 0xfffffu)) return false;
        // A direct load has one provenance on every path. Do not generate
        // states for unrelated branches (e.g. a material's lighting code).
        if (StorageWord(Def(m[3]))) return true;
        if (!Need(m[3], false)) return false;
        block.sinks.set(ids[m[3]].bit);
        return true;
    }

    bool Slice() {
        Block* current = nullptr;
        bool saw_tic = false;
        for (uint32_t i = 5; i < words.size(); i += words[i] >> 16u) {
            const auto w = At(i);
            const auto op = Code(w);
            if (op == Op::OpLabel) {
                current = &blocks[ids[w[1]].block];
                if (!entry_label) entry_label = w[1];
            }
            if (!current || op == Op::OpSwitch) continue;
            // Reject any use of a heap variable other than a direct array
            // access. An unrecognised pointer path cannot narrow residency.
            for (size_t k = 1; k < w.size(); ++k) {
                if (w[k] >= ids.size() || ids[w[k]].set != 2) continue;
                if (op != Op::OpAccessChain || k != 3 || w.size() != 5) return false;
                const auto binding = ids[w[k]].binding;
                if (binding > 5) return false;
                if (binding == 4) continue; // The sampler table is always complete.
                saw_tic = true;
                if (!Sink(*current, w[4])) return false;
            }
        }
        if (needed.empty()) return saw_tic;
        for (uint32_t i = ids[entry_label].at; i < words.size(); i += words[i] >> 16u) {
            const auto w = At(i);
            if (Code(w) == Op::OpBranchConditional && (w.size() < 4 || !Need(w[1], true))) return false;
        }
        for (size_t i = 0; i < needed.size(); ++i) {
            const auto& id = ids[needed[i]];
            const auto w = At(id.at);
            const Op op = Code(w);
            if (op == Op::OpPhi) {
                if (w.size() < 5 || !(w.size() & 1)) return false;
                for (size_t k = 3; k < w.size(); k += 2)
                    if (!Need(w[k], id.predicate)) return false;
            } else if (id.predicate && op >= Op::OpLogicalEqual && op <= Op::OpSelect) {
                const unsigned arity = op == Op::OpLogicalNot ? 1u : op == Op::OpSelect ? 3u : 2u;
                if (w.size() != 3 + arity) return false;
                for (size_t k = 3; k < w.size(); ++k)
                    if (!Need(w[k], true)) return false;
            } else if (!id.predicate && (op == Op::OpCopyObject || op == Op::OpBitcast)) {
                if (w.size() != 4 || !Need(w[3], false)) return false;
            }
        }
        return saw_tic;
    }

    Words Array(Words var, uint32_t stride) const {
        const auto ptr = Def(var[1]);
        if (Code(ptr) != Op::OpTypePointer || ptr.size() != 4) return {};
        const auto block = Def(ptr[3]);
        if (Code(block) != Op::OpTypeStruct || block.size() != 3 ||
            !ids[ptr[3]].offset_zero) return {};
        const auto a = Def(block[2]);
        if ((Code(a) != Op::OpTypeArray && Code(a) != Op::OpTypeRuntimeArray) ||
            a.size() < 3 || ids[block[2]].stride != stride) return {};
        return a;
    }

    bool Uniform(Words load, uint32_t& data) const {
        const auto chain = Def(load[3]);
        if (chain.size() != 7 || Code(chain) != Op::OpAccessChain || !Const(chain[4], 0)) return false;
        const auto var = Def(chain[3]);
        if (var.size() < 4 || Code(var) != Op::OpVariable ||
            var[3] != static_cast<uint32_t>(spv::StorageClass::Uniform)) return false;
        const auto a = Array(var, 16);
        if (a.size() != 4 || Code(a) != Op::OpTypeArray) return false;
        const auto vec = Def(a[2]);
        if (vec.size() != 4 || Code(vec) != Op::OpTypeVector || vec[3] != 4) return false;
        const auto row = Def(chain[5]), col = Def(chain[6]), len = Def(a[3]);
        if (Code(row) != Op::OpConstant || row.size() != 4 || row[3] >= 4096 ||
            Code(col) != Op::OpConstant || col.size() != 4 || col[3] >= 4 ||
            Code(len) != Op::OpConstant || len.size() != 4 || row[3] >= len[3]) return false;
        const auto& d = ids[chain[3]];
        if (d.set != local_set) return false;
        for (const auto& b : bindings) {
            if (b.binding != d.binding || !(b.stage_mask & stage_mask)) continue;
            if (b.type || b.count != 1 || b.cbuf_index >= 18 ||
                StageMaskToCbufStage(b.stage_mask) != StageMaskToCbufStage(stage_mask)) return false;
            data = (b.cbuf_index << 16) | (row[3] << 4) | (col[3] << 2);
            return true;
        }
        return false;
    }

    // Prove an exact storage word index only when every input is a literal
    // or a scalar from the draw's immutable uniform snapshot. Unsigned
    // 32-bit arithmetic wraps after each operation, including shifts.
    struct Address {
        using H = descriptor::HandleOp;
        const Proof& p;
        std::vector<uint32_t> code{descriptor::kPlanTag};
        uint32_t keys[descriptor::kNodes]{};
        unsigned visits = 0;

        uint32_t Emit(uint32_t id, unsigned depth) {
            if (depth > 32 || ++visits > 3 * descriptor::kNodes) return 0;
            for (uint32_t k = 0; k < code.size()/2; ++k)
                if (keys[k] == id) return k + 1;
            const auto w = p.Def(id);
            if (w.size() < 3) return 0;
            const auto type = p.Def(w[1]);
            if (Code(type) != Op::OpTypeBool &&
                (Code(type) != Op::OpTypeInt || type.size() != 4 || type[2] != 32)) return 0;
            H op;
            unsigned n = 2;
            uint32_t data = 32;
            switch (Code(w)) {
            case Op::OpConstant:
                if (w.size() != 4) return 0;
                op = H::Literal; n = 0; data = w[3]; break;
            case Op::OpLoad:
                if (w.size() < 4 || !p.Uniform(w, data)) return 0;
                op = H::Uniform; n = 0; break;
            case Op::OpShiftLeftLogical: case Op::OpShiftRightLogical: {
                if (w.size() != 5) return 0;
                const auto amount = p.Def(w[4]);
                if (Code(amount) != Op::OpConstant || amount.size() != 4 || amount[3] >= 32) return 0;
                op = Code(w) == Op::OpShiftLeftLogical ? H::Shl : H::Shr;
                break;
            }
            case Op::OpIAdd: op = H::Add; break;
            case Op::OpISub: op = H::Sub; break;
            case Op::OpIMul: op = H::Mul; break;
            case Op::OpLogicalAnd: case Op::OpBitwiseAnd: op = H::And; break;
            case Op::OpLogicalOr: case Op::OpBitwiseOr: op = H::Or; break;
            case Op::OpBitwiseXor: op = H::Xor; break;
            case Op::OpLogicalNot: op = H::Equal; n = 1; break;
            case Op::OpIEqual: op = H::Equal; break;
            case Op::OpULessThan: op = H::Less; break;
            case Op::OpSelect: op = H::Select; n = 3; break;
            default: return 0;
            }
            if (n && w.size() != n + 3) return 0;
            uint32_t key = static_cast<uint32_t>(op);
            for (unsigned i = 0; i < n; ++i) {
                const auto input = Emit(w[i+3], depth+1);
                if (!input) return 0;
                key |= input << ((i+1)*8);
            }
            if (code.size()/2 >= descriptor::kNodes) return 0;
            keys[code.size()/2] = id;
            code.push_back(key);
            code.push_back(data);
            return static_cast<uint32_t>(code.size()/2);
        }
    };

    bool StorageWord(Words w) {
        // Every lane in a subgroup broadcast/shuffle still reads one of the words in
        // the original buffer. A lane-dependent address forces a full scan.
        const Op op = Code(w);
        if (op == Op::OpGroupNonUniformBroadcastFirst && w.size() == 5) {
            w = Def(w[4]);
        } else if ((op == Op::OpGroupNonUniformBroadcast ||
                    op == Op::OpGroupNonUniformShuffle ||
                    op == Op::OpGroupNonUniformShuffleXor ||
                    op == Op::OpGroupNonUniformShuffleUp ||
                    op == Op::OpGroupNonUniformShuffleDown ||
                    op == Op::OpGroupNonUniformQuadBroadcast ||
                    op == Op::OpGroupNonUniformQuadSwap) && w.size() == 6) {
            w = Def(w[4]);
        }
        if (Code(w) == Op::OpCompositeExtract && w.size() == 5) w = Def(w[3]);
        if (Code(w) != Op::OpLoad || w.size() < 4) return false;
        const auto chain = Def(w[3]);
        if (chain.size() != 6 || Code(chain) != Op::OpAccessChain || !Const(chain[4], 0)) return false;
        const auto var = Def(chain[3]);
        if (var.size() < 4 || Code(var) != Op::OpVariable ||
            var[3] != static_cast<unsigned>(spv::StorageClass::StorageBuffer)) return false;
        auto type = Def(w[1]);
        if (Code(type) == Op::OpTypeVector && type.size() == 4) type = Def(type[2]);
        if (type.size() != 4 || Code(type) != Op::OpTypeInt || type[2] != 32) return false;
        const auto& declaration = ids[chain[3]];
        if (declaration.set != local_set) return false;
        for (size_t i = 0; i < bindings.size() && i < 256; ++i) {
            const auto& b = bindings[i];
            if (b.binding != declaration.binding || !(b.stage_mask & stage_mask)) continue;
            if (b.type != 1 || b.count != 1 || b.is_written) return false;
            auto& access = ids[w[3]];
            if (access.recorded) return true;
            access.recorded = true;
            std::vector<uint32_t> recipe;
            if (Code(Def(w[1])) == Op::OpTypeInt && Array(var, 4).size()) {
                Address address{*this};
                if (address.Emit(chain[5], 0)) recipe = std::move(address.code);
            }
            return plan.Record(static_cast<uint8_t>(i), static_cast<uint8_t>(stage_mask),
                               std::move(recipe));
        }
        return false;
    }

    bool Build() {
        Block* current = nullptr;
        bool ended = true;
        for (uint32_t i = ids[entry_label].at; i < words.size(); i += words[i] >> 16u) {
            const auto w = At(i);
            const auto op = Code(w);
            if (op == Op::OpLabel) {
                if (!ended) return false;
                current = &blocks[ids[w[1]].block];
                current->uses = current->sinks;
                ended = false;
                continue;
            }
            if (op == Op::OpFunctionEnd) return ended;
            if (!current || ended) return false;
            auto& block = *current;
            if (op == Op::OpBranch || op == Op::OpBranchConditional) {
                const bool conditional = op == Op::OpBranchConditional;
                if (w.size() < (conditional ? 4u : 2u)) return false;
                if (conditional) {
                    block.cond = ids[w[1]].bit;
                    block.uses.set(block.cond);
                }
                for (unsigned k = 0; k <= unsigned(conditional); ++k) {
                    const auto label = w[conditional ? 2u + k : 1u];
                    if (label >= ids.size() || ids[label].block == UINT16_MAX) return false;
                    block.target[k] = ids[label].block;
                }
                ended = true;
                continue;
            }
            if (op == Op::OpReturn || op == Op::OpKill || op == Op::OpUnreachable ||
                op == Op::OpTerminateInvocation) {
                ended = true;
                continue;
            }
            if (w.size() < 3 || w[2] >= ids.size()) continue;
            const Id& id = ids[w[2]];
            if (id.at != i || id.bit == kNoBit) continue;
            block.defined.set(id.bit);
            if (op == Op::OpPhi) {
                for (size_t k = 3; k < w.size(); k += 2) {
                    if (w[k+1] >= ids.size() || ids[w[k+1]].block == UINT16_MAX) return false;
                    block.phi.push_back({ids[w[k+1]].block, id.bit, ids[w[k]].bit});
                }
                continue;
            }
            Step s{op, id.bit, 0, 0, 0};
            if (id.predicate && op >= Op::OpLogicalEqual && op <= Op::OpSelect) {
                s.a = ids[w[3]].bit;
                if (w.size() > 4) s.b = ids[w[4]].bit;
                if (w.size() > 5) s.c = ids[w[5]].bit;
            } else if (id.predicate) {
                s.op = Op::OpUndef;
            } else if (op == Op::OpBitcast || op == Op::OpCopyObject) {
                s.op = Op::OpCopyObject;
                s.a = ids[w[3]].bit;
            } else {
                s.op = Op::OpCopyObject;
                s.a = StorageWord(w) ? kFalse : kTrue;
            }
            block.uses.set(s.a).set(s.b).set(s.c);
            block.steps.push_back(s);
        }
        return false;
    }

    // Backwards liveness drops branch decisions after their last use.
    // On a loop back-edge, phis read all inputs before any output is set.
    bool Liveness() {
        bool changed = true;
        for (unsigned pass = 0; changed && pass < 64; ++pass) {
            changed = false;
            for (size_t i = blocks.size(); i-- > 0;) {
                auto& b = blocks[i];
                for (const auto t : b.target) {
                    if (t == UINT16_MAX) continue;
                    const auto& next = blocks[t];
                    b.out |= next.in;
                    for (auto p : next.phi) if (p.predecessor == i) b.out.set(p.src);
                }
                const auto live = (b.out | b.uses) & ~b.defined;
                if (b.in != live) { b.in = live; changed = true; }
            }
        }
        return !changed;
    }

    static bool Eval(const Step& op, const State& s) {
        switch (op.op) {
        case Op::OpLogicalNot: return !s[op.a];
        case Op::OpLogicalAnd: return s[op.a] && s[op.b];
        case Op::OpLogicalOr: return s[op.a] || s[op.b];
        case Op::OpLogicalEqual: return s[op.a] == s[op.b];
        case Op::OpLogicalNotEqual: return s[op.a] != s[op.b];
        case Op::OpSelect: return s[op.a] ? s[op.b] : s[op.c];
        default: return s[op.a];
        }
    }

    bool Propagate() {
        if (!Liveness()) return false;
        struct Edge { State value; uint16_t src, dst; };
        std::vector<Edge> work{{State{}.set(kTrue), UINT16_MAX, 0}};
        std::vector<State> lanes;
        unsigned budget = 0;
        while (!work.empty()) {
            const auto e = work.back();
            work.pop_back();
            auto& b = blocks[e.dst];
            auto start = e.value & b.in;
            start.set(kTrue);
            for (auto p : b.phi) if (p.predecessor == e.src) start[p.dst] = e.value[p.src];
            if (std::find(b.visited.begin(), b.visited.end(), start) != b.visited.end()) continue;
            if (++budget > 8192 || b.visited.size() >= 128) return false;
            b.visited.push_back(start);
            lanes.assign(1, start);
            for (const auto& op : b.steps) {
                if (op.op == Op::OpUndef) {
                    const size_t n = lanes.size();
                    if (n >= 2048) return false;
                    lanes.resize(n*2);
                    for (size_t j = 0; j < n; ++j) {
                        lanes[j+n] = lanes[j];
                        lanes[j+n].set(op.dst);
                    }
                } else {
                    for (auto& s : lanes) s[op.dst] = Eval(op, s);
                }
            }
            for (const auto& s : lanes) {
                if ((s & b.sinks).any()) return false;
                const auto to = b.target[s[b.cond] ? 0 : 1];
                if (to != UINT16_MAX) {
                    if (work.size() >= 4096) return false;
                    work.push_back({s & b.out, e.dst, to});
                }
            }
        }
        return true;
    }
};
} // namespace

TicAccessPlan AnalyzeTicAccess(std::span<const uint32_t> words,
                               std::span<const DescriptorBindingSpec> bindings,
                               uint32_t stage_mask, uint32_t local_set) {
    if (words.size() < 6 || words.size() > (1u << 20) || words[0] != 0x07230203u ||
        words[3] < 2 || words[3] > 65536) return {};
    return Proof(words, bindings, stage_mask, local_set).Run();
}

} // namespace mariachii::shader
