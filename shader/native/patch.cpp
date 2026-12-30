// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/native/translate.h"

namespace mariachii::shader::native {
using Builtin = spv::BuiltIn;

void Translation::TessModes() {
    m.Require(Capability::Tessellation);
    const auto* env=input_.env;
    if (Stage()==ProgramStage::TessControl) {
        out.invocations=io.header[2]>>24;
        io.input_vertices=env && env->patch_vertices ? env->patch_vertices : out.invocations;
        if (!out.invocations || out.invocations>32 || io.input_vertices>32) {
            Reject("patch control points"); return;
        }
        m.Execution(Mode::OutputVertices,out.invocations);
        return;
    }
    io.input_vertices=io.link.control_vertices;
    if (!io.input_vertices) io.input_vertices=env && env->patch_vertices ? env->patch_vertices : 3u;
    if (io.input_vertices>32) { Reject("patch evaluation points"); return; }
    const auto params=env ? env->tess_params : 0x301u;
    switch (params&3) {
    case 0: m.Execution(Mode::Isolines); break;
    case 1: m.Execution(Mode::Triangles); break;
    case 2: m.Execution(Mode::Quads); break;
    default: Reject("tessellation domain"); return;
    }
    switch ((params>>4)&3) {
    case 0: m.Execution(Mode::SpacingEqual); break;
    case 1: m.Execution(Mode::SpacingFractionalOdd); break;
    case 2: m.Execution(Mode::SpacingFractionalEven); break;
    default: Reject("tessellation spacing"); return;
    }
    const unsigned primitive=(params>>8)&3;
    m.Execution(primitive==2 ? Mode::VertexOrderCw : Mode::VertexOrderCcw);
    if (!primitive) m.Execution(Mode::PointMode);
}

void Translation::PatchAccess(unsigned offset,Id vertex,bool store,bool patch,bool output,unsigned index) {
    const auto sc=output ? Storage::Output : Storage::Input;
    Id ptr=0;
    Id valid_out=0;
    if (patch && offset<24) {
        const bool outer=offset<16;
        auto& var=outer ? io.tess_outer : io.tess_inner;
        if (!var) {
            var=m.Builtin(outer ? Builtin::TessLevelOuter : Builtin::TessLevelInner,
                          m.Array(m.F32,outer ? 4 : 2),sc);
            m.Decorate(var,Decoration::Patch);
        }
        ptr=m.Access(sc,m.F32,var,K(offset%16/4));
    } else if (patch && offset>=32 && offset<512) {
        const unsigned slot=(offset-32)/4;
        auto& var=output ? io.patch_out[slot] : io.patch_in[slot];
        if (!var) {
            var=m.Variable(sc,m.F32);
            m.Decorate(var,Decoration::Patch);
            m.Decorate(var,Decoration::Location,slot/4);
            m.Decorate(var,Decoration::Component,slot%4);
        }
        ptr=var;
    } else if (patch) {
        Reject("patch attribute"); return;
    } else if (!store && (offset==0x2f0 || offset==0x2f4)) {
        if (Stage()!=ProgramStage::TessEvaluation) { Reject("tessellation coordinates"); return; }
        if (!io.tess_coord) io.tess_coord=m.Builtin(Builtin::TessCoord,m.Vector(m.F32,3));
        ptr=m.Access(Storage::Input,m.F32,io.tess_coord,K((offset-0x2f0)/4));
    } else if (!output) {
        Write(ins.D()+index,{ReadVertex(offset,vertex)});
        return;
    } else if (Stage()!=ProgramStage::TessControl) {
        Reject("patch output stage"); return;
    } else if (offset>=0x70 && offset<0x80) {
        if (!io.position)
            io.position=m.Builtin(Builtin::Position,m.Array(m.Vector(m.F32,4),out.invocations),sc);
        Id out_vertex=0;
        if (store) {
            // Hardware AST in TCS always writes the current invocation's output vertex (vertex reg is RZ).
            out_vertex=StateId(Builtin::InvocationId);
        } else {
            valid_out=m.Compare(Op::OpULessThan,vertex,K(out.invocations));
            out_vertex=m.Select(valid_out,vertex,zero);
        }
        ptr=m.Access(sc,m.F32,io.position,out_vertex,K((offset-0x70)/4));
    } else if (offset>=0x80 && offset<0x280) {
        auto& var=io.varying_out[(offset-0x80)/4];
        if (!var) {
            var=m.Variable(sc,m.Array(m.F32,out.invocations));
            m.Decorate(var,Decoration::Location,(offset-0x80)/16);
            m.Decorate(var,Decoration::Component,offset/4%4);
        }
        Id out_vertex=0;
        if (store) {
            // Hardware AST in TCS always writes the current invocation's output vertex (vertex reg is RZ).
            out_vertex=StateId(Builtin::InvocationId);
        } else {
            valid_out=m.Compare(Op::OpULessThan,vertex,K(out.invocations));
            out_vertex=m.Select(valid_out,vertex,zero);
        }
        ptr=m.Access(sc,m.F32,var,out_vertex);
    } else {
        Reject("patch control output"); return;
    }
    if (store) m.Emit(Op::OpStore,ptr,ToF(Read(ins.B()+index).id));
    else {
        Id val=ToU(m.Expr(m.F32,Op::OpLoad,ptr));
        if (valid_out) val=m.Select(valid_out,val,zero);
        Write(ins.D()+index,{val});
    }
}

void Translation::PixelInfo() {
    if (Stage()!=ProgramStage::Fragment || ins.U<81,3>()!=7) {
        Reject("pixel load stage"); return;
    }
    switch (ins.U<78,3>()) {
    case 1:
        if (!io.sample_mask) io.sample_mask=m.Builtin(Builtin::SampleMask,m.Array(m.S32,1));
        Dest(ToU(m.Expr(m.S32,Op::OpLoad,m.Access(Storage::Input,m.S32,io.sample_mask,zero))));
        break;
    case 3:
        m.Require(Capability::SampleRateShading);
        if (!io.sample_id) {
            io.sample_id=m.Builtin(Builtin::SampleId,m.S32);
            m.Decorate(io.sample_id,Decoration::Flat);
        }
        Dest(ToU(m.Expr(m.S32,Op::OpLoad,io.sample_id)));
        break;
    default: Reject("pixel load selector"); break;
    }
}

void Translation::Feedback() {
    const auto& env=*input_.env;
    m.Require(Capability::TransformFeedback);
    m.Execution(Mode::Xfb);
    std::array<bool,256> used{};
    for (unsigned b=0;b<4;++b) {
        auto count=env.xfb_varying_count[b];
        if (!count) continue;
        const auto stride=env.xfb_stride[b];
        if (count>128 || stride<count*4 || stride%4 || env.xfb_stream[b]) {
            Reject("transform feedback layout"); return;
        }
        auto attribute=[&](unsigned j) { return (env.xfb_layout[b][j/4]>>(8*(j%4)))&255; };
        for (unsigned i=0;i<count;++i) {
            const auto a=attribute(i);
            if (a==0xff) continue;
            Id var=0;
            unsigned width=1;
            if (a>=32 && a<160) var=io.varying_out[a-32];
            else if (a==28) { var=io.position; width=4; }
            else if (a==27) var=io.point;
            else if (a==25) var=io.layer;
            else if (a==26) var=io.viewport;
            if (!var || i+width>count || used[a]) { Reject("transform feedback varying"); return; }
            for (unsigned j=0;j<width;++j) {
                if (attribute(i+j)!=a+j) { Reject("transform feedback swizzle"); return; }
                used[a+j]=true;
            }
            m.Decorate(var,Decoration::XfbBuffer,b);
            m.Decorate(var,Decoration::XfbStride,stride);
            m.Decorate(var,Decoration::Offset,4*i);
            i+=width-1;
        }
    }
}

} // namespace mariachii::shader::native
