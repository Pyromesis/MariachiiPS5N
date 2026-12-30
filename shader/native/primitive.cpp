// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

namespace mariachii::shader::native {
using Builtin = spv::BuiltIn;

void Translation::GeometryModes() {
    m.Require(Capability::Geometry);
    const auto* env=input_.env;
    unsigned topology=env ? env->topology : 4u;
    if (io.link.has_tessellation && env) {
        topology=!(env->tess_params&0x300) ? 0u : !(env->tess_params&3) ? 1u : 4u;
    }
    Mode passthrough=Mode::OutputTriangleStrip;
    switch (topology) {
    case 0:
        io.input_vertices=1;
        m.Execution(Mode::InputPoints);
        passthrough=Mode::OutputPoints;
        break;
    case 1: case 2: case 3:
        io.input_vertices=2;
        m.Execution(Mode::InputLines);
        passthrough=Mode::OutputLineStrip;
        break;
    case 10: case 11:
        io.input_vertices=4;
        m.Execution(Mode::InputLinesAdjacency);
        passthrough=Mode::OutputLineStrip;
        break;
    case 12: case 13:
        io.input_vertices=6;
        m.Execution(Mode::InputTrianglesAdjacency);
        break;
    default:
        io.input_vertices=3;
        m.Execution(Mode::Triangles);
        break;
    }
    io.passthrough=(io.header[0]&(1u<<24))!=0;
    const auto invocations=io.header[2]>>24;
    const auto count=io.passthrough ? io.input_vertices : io.header[4]&4095;
    if (!invocations || invocations>32 || !count || count>1024) {
        Reject("geometry limits"); return;
    }
    m.Execution(Mode::Invocations,invocations);
    m.Execution(Mode::OutputVertices,count);
    if (io.passthrough) {
        m.Execution(passthrough);
        io.viewport_mask=m.Variable(Storage::Function,m.U32);
        m.Emit(Op::OpStore,io.viewport_mask,one);
        return;
    }
    switch ((io.header[3]>>24)&15) {
    case 1: m.Execution(Mode::OutputPoints); break;
    case 6: m.Execution(Mode::OutputLineStrip); break;
    case 7: m.Execution(Mode::OutputTriangleStrip); break;
    default: Reject("geometry output type"); break;
    }
}

Id Translation::ReadVertex(unsigned offset,Id vertex) {
    // ISBERD marks an invalid source vertex with the high bit. Avoid
    // forming even a transient out-of-range access chain for that case.
    const Id valid=m.Compare(Op::OpULessThan,vertex,K(io.input_vertices));
    const Id idx=m.Select(valid,vertex,zero);
    Id addr;
    if (offset>=0x70 && offset<0x80) {
        if (!io.position_in)
            io.position_in=m.Builtin(Builtin::Position,m.Array(m.Vector(m.F32,4),io.input_vertices));
        addr=m.Access(Storage::Input,m.F32,io.position_in,idx,K((offset-0x70)/4));
    } else if (offset>=0x80 && offset<0x280) {
        const auto slot=(offset-0x80)/4;
        if (io.link.producer && !((*io.link.producer)[slot/32] & (1u<<(slot%32)))) {
            const Id fallback=K((slot&3)==3 ? 0x3f800000u : 0u);
            return m.Select(valid,fallback,zero);
        }
        auto& var=io.interpolants[slot];
        if (!var) {
            var=m.Variable(Storage::Input,m.Array(m.F32,io.input_vertices));
            m.Decorate(var,Decoration::Location,slot/4);
            m.Decorate(var,Decoration::Component,slot%4);
        }
        addr=m.Access(Storage::Input,m.F32,var,idx);
    } else if (offset==0x60) {
        return StateId(Builtin::PrimitiveId);
    } else {
        Reject("primitive vertex input"); return zero;
    }
    return m.Select(valid,ToU(m.Expr(m.F32,Op::OpLoad,addr)),zero);
}

void Translation::GeometryInstruction() {
    if (Stage()!=ProgramStage::Geometry && !(ins.Opcode()==0x923 && io.input_vertices)) {
        Reject("geometry instruction"); return;
    }
    switch (ins.Opcode()) {
    case 0x34e:
        // Hardware stack allocation. Function-local memory is already
        // private to this invocation and starts at a relative offset of 0.
        if (ins.words[1] || ins.words[2] || ins.D()>=254) { Reject("geometry stack"); return; }
        Write(ins.D(),{zero});
        Write(ins.D()+1,{zero});
        return;
    case 0x357: case 0x957:
        if (ins.words[1] || ins.words[2]) Reject("geometry stack mode");
        return;
    case 0x923:
        // Relative vertex numbers already address the input array of
        // this invocation. No host-visible address is manufactured.
        if (ins.U<74,6>()) { Reject("vertex mapping"); return; }
        Dest(Plus(A().id,K(ins.U<40,16>())));
        return;
    default: break;
    }
    const unsigned operation=ins.U<78,2>();
    if (B().id!=zero) { Reject("geometry stream"); return; }
    const Id handle=A().id;
    Id join=0;
    if (guard!=m.True) {
        const auto emit=m.Fresh();
        join=m.Fresh();
        m.Emit(Op::OpSelectionMerge,join,spv::SelectionControlMask::MaskNone);
        m.Emit(Op::OpBranchConditional,guard,emit,join);
        m.Emit(Op::OpLabel,emit);
    }
    if (operation&1) {
        ExportPosition();
        m.Emit(Op::OpEmitVertex);
    }
    if (operation&2) m.Emit(Op::OpEndPrimitive);
    if (join) {
        m.Emit(Op::OpBranch,join);
        m.Emit(Op::OpLabel,join);
    }
    Dest(operation&1 ? Plus(handle,one) : handle);
}

void Translation::PassThrough() {
    // The renderer uses one viewport. Pass through the original primitive
    // only when bit zero remains in its final viewport coverage mask.
    const Id mask=m.Expr(m.U32,Op::OpLoad,io.viewport_mask);
    const auto emit=m.Fresh(), merge=m.Fresh();
    const Id visible=Test(And(mask,one));
    m.Emit(Op::OpSelectionMerge,merge,spv::SelectionControlMask::MaskNone);
    m.Emit(Op::OpBranchConditional,visible,emit,merge);
    m.Emit(Op::OpLabel,emit);
    const auto first=io.input_vertices==4 ? 1u : 0u;
    const auto step=io.input_vertices==6 ? 2u : 1u;
    for (unsigned v=first;v<io.input_vertices-first;v+=step) {
        auto forward=[&](unsigned address) { ExportWord(address,ReadVertex(address,K(v))); };
        for (unsigned i=0;i<4;++i) forward(0x70+i*4);
        for (unsigned i=0;i<128;++i) {
            if (!((io.link.interpolation[i/16]>>(2*(i%16)))&3)) continue;
            if (io.link.producer && !((*io.link.producer)[i/32]&(1u<<(i%32)))) continue;
            forward(0x80+i*4);
        }
        ExportPosition();
        m.Emit(Op::OpEmitVertex);
    }
    m.Emit(Op::OpEndPrimitive);
    m.Emit(Op::OpBranch,merge);
    m.Emit(Op::OpLabel,merge);
}

} // namespace mariachii::shader::native
