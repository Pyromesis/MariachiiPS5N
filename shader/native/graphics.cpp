// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"
#include "shader/native/maxwell.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>

namespace mariachii::shader::native {
using Builtin = spv::BuiltIn;

Id Translation::PushWord(unsigned i) {
    if (i >= 12) { Reject("push constant offset"); return zero; }
    if (!table_push) {
        const auto type = m.Declare(Op::OpTypeStruct,m.U32,m.U32,m.U32,m.U32,m.U32,m.U32,
                                    m.U32,m.U32,m.U32,m.U32,m.U32,m.U32);
        m.Decorate(type,Decoration::Block);
        for (unsigned j=0; j<12; ++j) m.Member(type,j,Decoration::Offset,4*j);
        table_push = m.Variable(Storage::PushConstant,type);
    }
    return m.Expr(m.U32,Op::OpLoad,m.Access(Storage::PushConstant,m.U32,table_push,K(i)));
}

void Translation::ClipStatus() {
    if (Stage()!=ProgramStage::Vertex) { Reject("clip status stage"); return; }
    // Per-vertex Vulkan invocations cannot see the other vertices that
    // complete a primitive. Classify it as mixed until fixed-function clipping
    // can see all endpoints. This executes the full shading path.
    const unsigned mode=ins.U<76,3>();
    const bool mixed=mode==3 || mode==7;
    const Id result=(mixed || mode==4) ? m.True : m.False;
    const auto predicate=Predicate(ins.U<87,4>());
    SetPredicate(ins.U<81,3>(),Combine(result,ins.U<74,2>(),predicate));
    SetPredicate(ins.U<84,3>(),Combine(Inv(result),ins.U<74,2>(),predicate));
}

Id Translation::GraphicsRegister(unsigned index) {
    if (io.input_vertices && index==0x1d) return K(io.input_vertices<<16);
    if ((Stage()==ProgramStage::Geometry || Stage()==ProgramStage::TessControl) && index==0x11)
        return StateId(Builtin::InvocationId);
    if (Stage()==ProgramStage::Vertex && (index==0x1e || index==0x1f)) {
        // Canonical homogeneous bounds. The host rasterizer applies the
        // actual guard band, with no speculative primitive rejection.
        return K(0x3f800000u);
    }
    if (Stage()==ProgramStage::Fragment) {
        if (index==0x12) {
            return K((input_.env && input_.env->y_negate) ? 0xbf800000u : 0x3f800000u);
        }
        if (index==0x13) {
            if (!io.helper) io.helper=m.Builtin(Builtin::HelperInvocation,m.Bool);
            return m.Select(m.Expr(m.Bool,Op::OpLoad,io.helper),K(UINT32_MAX),zero);
        }
        // The renderer uses one fragment per pixel, including multisample
        // passes. Width and height occupy separate byte fields.
        if (index==0x84) return K(0x10100);
    }
    if (index==0x1c) return zero; // SR_AFFINITY
    Reject("graphics system register");
    return zero;
}

Id Translation::Varying(unsigned component, bool output, bool centroid, bool flat,
                        unsigned qualifier_override) {
    if (component>=128) { Reject("varying offset"); return zero; }
    Id& var=output ? io.varying_out[component] : io.interpolants[component];
    if (!var) {
        const auto sc = output ? Storage::Output : Storage::Input;
        var=m.Variable(sc,m.F32);
        if (output) m.InitialStore(var,m.Real((component&3)==3 ? 1.0f : 0.0f));
        m.Decorate(var,Decoration::Location,component/4);
        m.Decorate(var,Decoration::Component,component%4);
        const auto qualifier = qualifier_override != UINT32_MAX
            ? qualifier_override
            : ((io.link.interpolation[component/16] >> ((component%16)*2))&3);
        if (flat || qualifier==1) m.Decorate(var,Decoration::Flat);
        else {
            if (qualifier==3) m.Decorate(var,Decoration::NoPerspective);
            if (centroid && !output) io.centroid[component]=true;
        }
    }
    return var;
}

Id Translation::AttributeWord(unsigned offset, Id vertex) {
    if (Stage()==ProgramStage::Geometry) return ReadVertex(offset,vertex);
    if (Stage()!=ProgramStage::Vertex || vertex!=zero) { Reject("vertex source"); return zero; }
    if (offset==0x2f8) {
        m.Require(Capability::DrawParameters);
        return Minus(StateId(Builtin::InstanceIndex), StateId(Builtin::BaseInstance));
    }
    if (offset==0x2fc) return StateId(Builtin::VertexIndex);
    if (offset<0x80 || offset>=0x280) { Reject("vertex input"); return zero; }
    const auto location=(offset-0x80)/16, component=offset/4%4;
    const auto* env=input_.env;
    const auto field=env && env->has_vtx_attribs ? env->vtx_attrib_regs[location] : 0;
    const auto kind=(field>>27)&7;
    const auto base=kind==3 ? m.S32 : kind==4 ? m.U32 : m.F32;
    const auto type=m.Vector(base,4);
    auto& var=io.attributes[location];
    if (!var) {
        var=m.Variable(Storage::Input,type);
        m.Decorate(var,Decoration::Location,location);
    }
    return ToU(m.Extract(base,m.Expr(type,Op::OpLoad,var),component));
}

void Translation::ExportWord(unsigned offset, Id bits) {
    Id addr=0;
    Id type=m.F32;
    if (offset>=0x70 && offset<0x80) {
        if (!io.position) {
            io.position=m.Builtin(Builtin::Position,m.Vector(m.F32,4),Storage::Output);
            // Partial position exports leave the unwritten channels at
            // (0,0,0,1), including W for screen-space XY-only programs.
            m.InitialStore(io.position,m.DefaultPosition());
        }
        addr=m.Access(Storage::Output,m.F32,io.position,K((offset-0x70)/4));
    } else if (offset>=0x80 && offset<0x280) {
        addr=Varying((offset-0x80)/4,true);
    } else if (offset==0x6c) {
        if (!io.point) io.point=m.Builtin(Builtin::PointSize,m.F32,Storage::Output);
        addr=io.point;
    } else if (offset==0x64 || offset==0x68) {
        const bool layer=offset==0x64;
        auto& var=layer ? io.layer : io.viewport;
        type=m.S32;
        if (!var) {
            if (Stage()!=ProgramStage::Geometry)
                m.Require(layer ? Capability::ShaderLayer : Capability::ShaderViewportIndex);
            else m.Require(layer ? Capability::Geometry : Capability::MultiViewport);
            var=m.Builtin(layer ? Builtin::Layer : Builtin::ViewportIndex,type,Storage::Output);
        }
        addr=var;
    } else if (offset>=0x2c0 && offset<0x2e0) {
        const auto index=(offset-0x2c0)/4;
        if (!io.clips) {
            m.Require(Capability::ClipDistance);
            io.clip_count=std::bit_width((io.header[18]&255u) | (1u<<index));
            io.clips=m.Builtin(Builtin::ClipDistance,m.Array(m.F32,io.clip_count),Storage::Output);
        }
        if (index>=io.clip_count) { Reject("clip distance extent"); return; }
        addr=m.Access(Storage::Output,m.F32,io.clips,K(index));
    } else if (offset==0x3a0 && io.passthrough) {
        m.Emit(Op::OpStore,io.viewport_mask,bits);
        return;
    } else if (offset==0x5c) {
        // A variable-rate table index has no effect at fixed 1x1 shading.
        return;
    } else {
        unsigned leg_vec = 0, leg_comp = 0;
        if (DecodeLegacyVarying(offset, leg_vec, leg_comp)) {
            int8_t loc = io.link.legacy_map ? (*io.link.legacy_map)[leg_vec] : -1;
            if (loc < 0) {
                uint32_t used = 0u;
                const auto* hbytes = reinterpret_cast<const uint8_t*>(io.header.data());
                for (unsigned l = 0; l < 32u; ++l) {
                    const uint8_t nib = (hbytes[54u + (l >> 1)] >> ((l & 1u) * 4u)) & 0xFu;
                    const uint8_t imap = (io.link.interpolation[l >> 2] >> ((l & 3u) * 8u)) & 0xFFu;
                    if (nib != 0u || imap != 0u || io.varying_out[l * 4u] || io.varying_out[l * 4u + 1u] ||
                        io.varying_out[l * 4u + 2u] || io.varying_out[l * 4u + 3u]) {
                        used |= (1u << l);
                    }
                }
                if (io.link.legacy_map) {
                    for (int8_t mapped : *io.link.legacy_map) {
                        if (mapped >= 0 && mapped < 32) used |= (1u << static_cast<unsigned>(mapped));
                    }
                }
                for (int l = 0; l < 32; ++l) {
                    if ((used & (1u << static_cast<unsigned>(l))) == 0u) {
                        loc = static_cast<int8_t>(l);
                        break;
                    }
                }
                if (loc < 0) { Reject("legacy varying overflow"); return; }
                if (io.link.legacy_map) (*io.link.legacy_map)[leg_vec] = loc;
            }
            const unsigned qual = (io.link.legacy_interp[leg_vec] >> (leg_comp * 2u)) & 3u;
            addr = Varying(static_cast<unsigned>(loc) * 4u + leg_comp, true, false, false, qual);
        } else {
            char msg[48];
            std::snprintf(msg, sizeof(msg), "vertex export off=0x%x", offset);
            Reject(msg);
            return;
        }
    }
    m.Emit(Op::OpStore,addr,m.Cast(type,bits));
}

void Translation::Attribute(bool store) {
    const bool tess=Stage()==ProgramStage::TessControl || Stage()==ProgramStage::TessEvaluation;
    if (!tess && Stage()!=ProgramStage::Vertex && Stage()!=ProgramStage::Geometry) {
        Reject("attribute stage"); return;
    }
    const auto offset=ins.U<40,10>();
    if (ins.Bit<77>() || ins.A()!=255 || (offset&3) ||
        (!tess && (ins.Bit<76>() || (!store && ins.Bit<79>())))) {
        Reject("indirect attribute"); return;
    }
    const unsigned n=ins.U<74,2>()+1;
    const auto vertex=Read(store ? ins.C() : ins.B()).id;
    const auto active=guard;
    Id merge=0;
    if (store && active!=m.True) {
        const auto label=m.Fresh();
        merge=m.Fresh();
        m.Emit(Op::OpSelectionMerge,merge,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,active,label,merge);
        m.Emit(Op::OpLabel,label);
    }
    for (unsigned j=0; j<n; ++j) {
        if (tess && (!store || Stage()==ProgramStage::TessControl))
            PatchAccess(offset+4*j,vertex,store,ins.Bit<76>(),store || ins.Bit<79>(),j);
        else if (store) ExportWord(offset+4*j,Read(ins.B()+j).id);
        else Write(ins.D()+j,{AttributeWord(offset+4*j,vertex)});
    }
    if (merge) {
        m.Emit(Op::OpBranch,merge);
        m.Emit(Op::OpLabel,merge);
    }
}

Id Translation::FragmentInput(unsigned addr, bool centroid, bool flat) {
    const auto coord = [&](unsigned index) {
        const auto type=m.Vector(m.F32,4);
        if (!io.frag_coord) io.frag_coord=m.Builtin(Builtin::FragCoord,type);
        return m.Extract(m.F32,m.Expr(type,Op::OpLoad,io.frag_coord),index);
    };
    if (addr>=0x70 && addr<0x80) {
        const Id value=coord((addr-0x70)/4);
        if (addr==0x7c) io.inv_w.emplace_back(value,centroid);
        return value;
    }
    if (addr==0x3b8 || addr==0x3bc) {
        if (!io.bary_coord) {
            m.Extension("SPV_KHR_fragment_shader_barycentric");
            m.Require(Capability::FragmentBarycentricKHR);
            io.bary_coord = m.Builtin(Builtin::BaryCoordKHR, m.Vector(m.F32, 3));
        }
        const unsigned comp = (addr == 0x3b8) ? 1u : 2u;
        const Id value = m.Extract(m.F32, m.Expr(m.Vector(m.F32, 3), Op::OpLoad, io.bary_coord), comp);
        if (!flat) {
            const Id numerator = m.Precise(m.Binary(Op::OpFMul, value, coord(3)));
            io.numerators.push_back({numerator, value, centroid});
            return numerator;
        }
        return value;
    }
    if (addr==0x3fc) {
        if (!io.facing) io.facing=m.Builtin(Builtin::FrontFacing,m.Bool);
        return ToF(m.Select(m.Expr(m.Bool,Op::OpLoad,io.facing),K(UINT32_MAX),zero));
    }
    if (addr==0x2e0 || addr==0x2e4) {
        const auto type=m.Vector(m.F32,2);
        if (!io.point_coord) io.point_coord=m.Builtin(Builtin::PointCoord,type);
        return m.Extract(m.F32,m.Expr(type,Op::OpLoad,io.point_coord),(addr-0x2e0)/4);
    }
    if (addr==0x60 && io.link.primitive_id_location!=UINT32_MAX) {
        if (!io.primitive) {
            io.primitive=m.Variable(Storage::Input,m.U32);
            m.Decorate(io.primitive,Decoration::Location,io.link.primitive_id_location);
            m.Decorate(io.primitive,Decoration::Flat);
        }
        return ToF(m.Expr(m.U32,Op::OpLoad,io.primitive));
    }
    if (addr==0x60 || addr==0x64) {
        Id& var=addr==0x60 ? io.primitive : io.layer_in;
        if (!var) {
            m.Require(Capability::Geometry);
            var=m.Builtin(addr==0x60 ? Builtin::PrimitiveId : Builtin::Layer,m.S32);
            m.Decorate(var,Decoration::Flat);
        }
        return ToF(m.Expr(m.S32,Op::OpLoad,var));
    }
    unsigned slot = 0;
    unsigned qualifier = 0;
    if (addr >= 0x80 && addr < 0x280) {
        slot = (addr - 0x80) / 4;
        qualifier = io.link.interpolation[slot/16] >> ((slot%16)*2) & 3;
    } else {
        unsigned leg_vec = 0, leg_comp = 0;
        if (!DecodeLegacyVarying(addr, leg_vec, leg_comp)) {
            Reject("fragment input");
            return m.Real(0);
        }
        const int8_t loc = io.link.legacy_map ? (*io.link.legacy_map)[leg_vec] : -1;
        if (loc < 0) return m.Real(leg_comp == 3u ? 1.0f : 0.0f);
        slot = static_cast<unsigned>(loc) * 4u + leg_comp;
        qualifier = (io.link.legacy_interp[leg_vec] >> (leg_comp * 2u)) & 3u;
    }
    if (slot < 128u && io.per_vertex_slot[slot]) {
        Reject("mixed per-vertex location");
        return m.Real(0);
    }
    const bool prim_flat=(io.link.flat_mask[slot/32] >> (slot%32)) & 1u;
    const Id value = (io.link.producer && !((*io.link.producer)[slot/32] & (1u<<(slot%32))))
        ? m.Real((slot&3)==3 ? 1.0f : 0.0f)
        : m.Expr(m.F32,Op::OpLoad,Varying(slot,false,centroid,flat || prim_flat,qualifier));
    // IPA.PASS returns the numerator of perspective interpolation. The
    // guest performs the reciprocal-W multiply separately.
    if (qualifier==2 && !flat) {
        const Id numerator=m.Precise(m.Binary(Op::OpFMul,value,coord(3)));
        io.numerators.push_back({numerator,value,centroid});
        return numerator;
    }
    return value;
}

void Translation::Interpolate() {
    if (Stage()!=ProgramStage::Fragment || ins.U<76,2>()>2 || ins.U<78,2>()>1 ||
        ins.U<81,3>()!=7) { Reject("interpolation mode"); return; }
    unsigned addr=ins.C()*4;
    const Id base=ins.Opcode()==0x526 ? Read(ins.A(),true).id : zero;
    const auto fetch=[&](unsigned offset) {
        return FragmentInput(offset,ins.U<76,2>()==1u,ins.Bit<78>());
    };
    Id value;
    if (m.Known(base)) value=fetch(addr+m.Bits(base));
    else {
        // An indirect IPA can walk a varying array using a uniform byte
        // offset. Only materialize slots declared in the input map.
        value=m.Real(0);
        bool found=false;
        for (unsigned slot=0;slot<128;++slot) {
            if (!(io.link.interpolation[slot/16] >> (2*(slot%16)) & 3)) continue;
            const unsigned next=0x80+slot*4;
            const Id take=m.Compare(Op::OpIEqual,base,K(next-addr));
            value=m.Select(take,fetch(next),value);
            found=true;
        }
        if (!found) { Reject("indirect interpolation map"); return; }
    }
    if (ins.Bit<72>()) value=ClampUnit(value);
    Dest(ToU(value));
}

Id Translation::PerVertexInput(unsigned addr, unsigned vertex) {
    if (addr < 0x80u || addr >= 0x280u || (addr & 3u) != 0u || vertex >= 3u) {
        Reject("per-vertex attribute");
        return m.Real(0);
    }
    const unsigned slot = (addr - 0x80u) / 4u;
    const unsigned loc = slot / 4u;
    const unsigned comp = slot % 4u;
    if (io.link.producer && !((*io.link.producer)[slot / 32u] & (1u << (slot % 32u))))
        return m.Real(comp == 3u ? 1.0f : 0.0f);
    if (io.interpolants[slot]) {
        Reject("mixed per-vertex location");
        return m.Real(0);
    }
    if (!io.per_vertex_slot[slot]) {
        m.Extension("SPV_KHR_fragment_shader_barycentric");
        m.Require(Capability::FragmentBarycentricKHR);
        const Id var = m.Variable(Storage::Input, m.Array(m.F32, 3));
        m.Decorate(var, Decoration::Location, loc);
        m.Decorate(var, Decoration::Component, comp);
        m.Decorate(var, Decoration::PerVertexKHR);
        io.per_vertex_slot[slot] = var;
    }
    return m.Expr(m.F32, Op::OpLoad, m.Access(Storage::Input, m.F32, io.per_vertex_slot[slot], K(vertex)));
}

void Translation::LoadTram() {
    if (Stage() != ProgramStage::Fragment || ins.A() != 0x3fu) {
        Reject("LDTRAM mode");
        return;
    }
    const unsigned addr = ins.C() * 4u;
    if (ins.Bit<72>()) {
        Write(ins.D(), {ToU(PerVertexInput(addr, 2u))});
    } else {
        Write(ins.D(), {ToU(PerVertexInput(addr, 0u))});
        Write(ins.D() + 1u, {ToU(PerVertexInput(addr, 1u))});
    }
}

void Translation::QuadAdd() {
    if (ins.U<78,2>()) { Reject("quad rounding"); return; }
    const Id select=Shl(And(SystemRegister(0),K(3)),one);
    const Id mode=And(Shr(K(ins.B()),Minus(K(6),select)),K(3));
    const bool flush=ins.Bit<80>();
    if (!flush && hw_ftz_f32_) {
        const Id a_raw = Read(ins.A()).id;
        const Id b_raw = Read(ins.C()).id;
        const Id a_bits = m.Select(m.Compare(Op::OpIEqual,mode,K(2)),Xor(a_raw,K(0x80000000u)),a_raw);
        const Id b_bits = m.Select(m.Compare(Op::OpIEqual,mode,K(1)),Xor(b_raw,K(0x80000000u)),b_raw);
        const Id sum_bits = F64ToF32BitsExact(
            m.Precise(m.Binary(Op::OpFAdd,F32BitsToF64Exact(a_bits),F32BitsToF64Exact(b_bits))));
        Dest(m.Select(m.Compare(Op::OpIEqual,mode,K(3)),a_bits,sum_bits));
        return;
    }
    auto source=[&](Id bits,unsigned negate) {
        const Id value=ToF(m.Select(m.Compare(Op::OpIEqual,mode,K(negate)),Xor(bits,K(0x80000000)),bits));
        return flush ? Flush(value) : value;
    };
    const Id a=source(Read(ins.A()).id,2), b=source(Read(ins.C()).id,1);
    Id sum=m.Precise(m.Binary(Op::OpFAdd,a,b));
    if (flush) sum=Flush(sum);
    Dest(ToU(m.Select(m.Compare(Op::OpIEqual,mode,K(3)),a,sum)));
}

void Translation::Discard() {
    if (Stage()!=ProgramStage::Fragment) { Reject("discard stage"); return; }
    const auto test=Combine(guard,0,Predicate(ins.U<87,4>()));
    if (test==m.False) return;
    // Derivative and subgroup operations after a discard still need the
    // helper lane. Suppress side effects without terminating it prematurely.
    m.Extension("SPV_EXT_demote_to_helper_invocation");
    m.Require(Capability::DemoteToHelperInvocationEXT);
    warp_ballot_label_ = 0;
    if (test==m.True) { m.Emit(Op::OpDemoteToHelperInvocationEXT); return; }
    const auto yes=m.Fresh(), merge=m.Fresh();
    m.Emit(Op::OpSelectionMerge,merge,spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional,test,yes,merge);
    m.Emit(Op::OpLabel,yes);
    m.Emit(Op::OpDemoteToHelperInvocationEXT);
    m.Emit(Op::OpBranch,merge);
    m.Emit(Op::OpLabel,merge);
}

void Translation::ExportFragment() {
    const auto color_map=io.header[18];
    const auto flags=io.header[19];
    unsigned reg=0;
    for (unsigned i=0; i<8; ++i) {
        const auto mask=(color_map>>(i*4))&15;
        if (!mask) continue;
        auto& var=io.colors[i];
        if (!var) {
            var=m.Variable(Storage::Output,m.Vector(m.F32,4));
            m.Decorate(var,Decoration::Location,i);
        }
        Id channels[4];
        for (unsigned j=0; j<4; ++j)
            channels[j]=mask&(1u<<j) ? ToF(Read(reg+j).id) : m.Real(j==3 ? 1.0f : 0.0f);
        m.Emit(Op::OpStore,var,VectorOf(m.F32,channels,4));
        reg+=4;
    }
    if (flags&1) {
        if (!io.samples) io.samples=m.Builtin(Builtin::SampleMask,m.Array(m.S32,1),Storage::Output);
        m.Emit(Op::OpStore,m.Access(Storage::Output,m.S32,io.samples,zero),ToI(Read(reg).id));
    }
    if (flags&2) {
        if (!io.depth) {
            io.depth=m.Builtin(Builtin::FragDepth,m.F32,Storage::Output);
            m.Execution(Mode::DepthReplacing);
        }
        m.Emit(Op::OpStore,io.depth,ToF(Read(reg+1).id));
    }
}

void Translation::ExportPosition() {
    if (!io.link.raster_source || !io.position) return;
    const auto* env=input_.env;
    const auto load = [&](unsigned i) {
        return m.Expr(m.F32,Op::OpLoad,m.Access(Storage::Output,m.F32,io.position,K(i)));
    };
    const auto store = [&](unsigned i, Id x) {
        m.Emit(Op::OpStore,m.Access(Storage::Output,m.F32,io.position,K(i)),x);
    };
    if (env && !env->viewport_scale_offset_enabled) {
        out.uses_render_area=true;
        for (unsigned i=0; i<2; ++i) {
            const Id dim=ToF(PushWord(i));
            const Id scale=m.Binary(Op::OpFDiv,m.Real(2),dim);
            store(i,m.Binary(Op::OpFSub,m.Binary(Op::OpFMul,load(i),scale),m.Real(1)));
        }
    }
    if (env && env->y_negate) store(1,m.Unary(Op::OpFNegate,load(1)));
    if (!env || !env->depth_zero_to_one) {
        const Id sum=m.Binary(Op::OpFAdd,load(2),load(3));
        store(2,m.Binary(Op::OpFMul,sum,m.Real(0.5f)));
    }
}

void Translation::Epilogue() {
    if (Stage()==ProgramStage::Fragment) ExportFragment();
    if (Stage()==ProgramStage::Vertex || Stage()==ProgramStage::TessEvaluation) ExportPosition();
    if (io.passthrough) PassThrough();
    if ((Stage()==ProgramStage::Task || Stage()==ProgramStage::Mesh) && !io.split_epilogue) {
        if (Stage()==ProgramStage::Task) TaskEpilogue();
        else MeshEpilogue();
    }
}

Switch2SpirvOutput Translation::Raster(const StageLink& link) {
    auto view=input_.program;
    if (!view.Valid() || view.isa!=ProgramIsa::Sm86 || view.size%16 ||
        !input_.abi.Compatible()) {
        Reject("graphics source or layout"); return std::move(out);
    }
    io.link=link;
    std::memcpy(io.header.data(),view.bytes,view.HeaderSize());
    view.bytes+=view.HeaderSize();
    view.size-=view.HeaderSize();
    Model model;
    switch (Stage()) {
    case ProgramStage::Fragment:
        model=Model::Fragment;
        m.Execution(Mode::OriginUpperLeft);
        std::copy_n(io.header.begin()+6,8,io.link.interpolation.begin());
        break;
    case ProgramStage::Vertex: model=Model::Vertex; break;
    case ProgramStage::Geometry: model=Model::Geometry; GeometryModes(); break;
    case ProgramStage::TessControl: model=Model::TessellationControl; TessModes(); break;
    case ProgramStage::TessEvaluation: model=Model::TessellationEvaluation; TessModes(); break;
    default: Reject("graphics stage"); return std::move(out);
    }
    if (model==Model::Vertex && link.raster_source && input_.env && !input_.env->topology) {
        const float size=input_.env->point_size;
        io.point=m.Builtin(Builtin::PointSize,m.F32,Storage::Output);
        m.InitialStore(io.point,m.Real(size>0 ? size : 1.0f));
    }
    const Fetch fetch(view);
    const uint32_t end=Word(std::min<size_t>(view.size,1u<<20));
    Plan(fetch,end);
    if (!Failed()) Region(fetch,0,function_limit,0);
    if (!Failed() && !terminated) Reject("incomplete graphics control flow");
    if (!Failed() && link.raster_source && Stage()!=ProgramStage::Fragment &&
        input_.env && input_.env->has_xfb) Feedback();
    if (model==Model::Fragment) {
        // With one invocation per sample, the covered centroid is that sample.
        for (unsigned i=0;i<io.centroid.size();++i)
            if (io.centroid[i]) m.Decorate(io.interpolants[i],
                    io.sample_id ? Decoration::Sample : Decoration::Centroid);
    }
    if (!Failed()) FinishResources();
    if (!Failed()) {
        if (link.producer && Stage()!=ProgramStage::Fragment) {
            link.producer->fill(0);
            for (unsigned i=0;i<io.varying_out.size();++i)
                if (io.varying_out[i]) (*link.producer)[i/32]|=1u<<(i%32);
        }
        out.spirv=m.Assemble(model);
        out.ok=true;
    }
    return std::move(out);
}

Switch2SpirvOutput CompileStage(const CompileInput& source, const StageLink& link) {
    if (source.program.isa == ProgramIsa::Maxwell) {
        return CompileMaxwellStage(source, link);
    }
    return Translation(source).Raster(link);
}

} // namespace mariachii::shader::native
