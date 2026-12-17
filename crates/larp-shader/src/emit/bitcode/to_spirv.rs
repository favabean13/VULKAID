//! The module as SPIR-V for Vulkan 1.3 (the Vulkan port's backend): the same instructions the
//! bitcode writer writes, converted one by one, with the `dx.op` calls as the SPIR-V that does
//! what D3D12 does for them.
//!
//! Resources bind as `-fvk-bind-*` would bind the HLSL that declared them: register space `n`
//! is descriptor set `n`, a register's binding is its number plus [`SHIFT_CBV`], [`SHIFT_SRV`],
//! [`SHIFT_UAV`] or [`SHIFT_SAMPLER`] by class, the view heap is binding 0 of set
//! [`VIEW_HEAP_SET`] and the sampler heap binding 0 of set [`SAMPLER_HEAP_SET`] (arrays of each
//! kind of descriptor over one binding: mutable descriptors on the host).
//!
//! Signature elements are matched by `Location`: an element's register row, at its first
//! column's `Component` (a pixel target at its target index). A mesh shader's per-primitive
//! rows follow its per-vertex ones ([`PRIM_LOCATION_BASE`]).
//!
//! Where D3D defines what SPIR-V leaves undefined, the conversion spells D3D's rule out:
//! float-to-integer conversions saturate and give 0 for NaN, bit-field widths and offsets are
//! taken modulo 32, `firstbit_hi` counts from the top bit, and `SV_VertexID` and
//! `SV_InstanceID` leave out the draw's base vertex and instance.
//!
//! Resource descriptors, images and pointers are never carried from one block to another: each
//! use reads its descriptor again (control flow made structured may run a value through a
//! variable, which these cannot be put in).

use std::collections::HashMap;

use super::{Bin, Cast, Const, Module, Op, Rmw, Term, Ty, TypeDef, V, pred};
use crate::emit::container::SigElement;
use crate::emit::shader::{Geometry, Mesh};
use crate::emit::spirv::cfg::{self, A, Ins, Phi};
use crate::emit::spirv::{Builder, builtin, cap, deco, exec, glsl, op, scope, sem, storage};

/// Binding of a CBV register `b<n>`: `n` plus this.
pub const SHIFT_CBV: u32 = 0;
/// Binding of an SRV register `t<n>`.
pub const SHIFT_SRV: u32 = 256;
/// Binding of a UAV register `u<n>`.
pub const SHIFT_UAV: u32 = 512;
/// Binding of a sampler register `s<n>`.
pub const SHIFT_SAMPLER: u32 = 768;
/// The descriptor set of the view heap (binding 0).
pub const VIEW_HEAP_SET: u32 = 2;
/// The descriptor set of the sampler heap (binding 0).
pub const SAMPLER_HEAP_SET: u32 = 3;
/// The binding of set 0 the pixel stage's user data is at (every other stage's is at 0).
pub const PIXEL_USER_DATA_BINDING: u32 = 1;
/// What the pixel stage adds to the binding of each of its other registers (sets 0 and 1): a
/// D3D12 root signature gives each stage parameters of its own on the same registers, and a
/// Vulkan binding is seen by every stage (`larp_vk::PIXEL_SHIFT`).
pub const PIXEL_SHIFT: u32 = 1024;
/// A mesh shader's per-primitive element at row `r` is at `Location` this plus `r`.
pub const PRIM_LOCATION_BASE: u32 = 16;

/// The kind of program.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Stage {
    Vertex,
    Pixel,
    Compute,
    Mesh(Mesh),
    Geometry(Geometry),
}

/// What the program declares beyond its code.
pub(crate) struct Interface<'a> {
    pub stage: Stage,
    pub inputs: &'a [SigElement],
    pub outputs: &'a [SigElement],
    pub prims: &'a [SigElement],
    /// The thread group (compute and mesh).
    pub threads: Option<[u32; 3]>,
    /// Bytes of the user-data constant buffer.
    pub user_data_bytes: u32,
    /// ForceEarlyDepthStencil.
    pub early_depth: bool,
    /// The lanes of a wave the program was translated for (D3D12's `WaveSize`), which the
    /// host asks of the pipeline: written as `OpModuleProcessed "larp.wave_size=<n>"`.
    pub wave_size: Option<u32>,
}

/// Where a resource handle reads.
#[derive(Clone, Copy, Debug)]
enum Res {
    /// `createHandleFromBinding`: register space, register, class (0 SRV, 1 UAV, 2 CBV, 3
    /// sampler).
    Bind { space: u32, reg: u32, class: u8 },
    /// `createHandleFromHeap`: the index's id.
    Heap {
        index: u32,
        sampler: bool,
        nonuniform: bool,
    },
}

/// A handle with what its annotation says.
#[derive(Clone, Copy, Debug)]
struct Handle {
    res: Res,
    /// DXIL resource kind (2 Texture2D, 10 typed buffer, 11 raw, 12 structured, 13 cbuffer,
    /// 14 sampler, 16 ray-tracing structure...).
    kind: u8,
    uav: bool,
    rov: bool,
    /// Component type (4 i32, 5 u32, 9 f32...).
    comp: u8,
    /// A structured buffer's stride, a constant buffer's bytes.
    size: u32,
}

/// The numeric kind of a texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Num {
    F32,
    I32,
    U32,
    I64,
    U64,
}

/// An image's shape.
#[derive(Clone, Copy, Debug)]
struct Img {
    dim: u32,
    arrayed: bool,
    ms: bool,
    /// Coordinates (with the array layer).
    coords: u32,
    /// Offset components.
    offsets: u32,
}

/// What a module value converted to.
#[derive(Clone, Debug)]
enum Val {
    Id(u32),
    /// A struct result: one id per field.
    Agg(Vec<u32>),
    /// A vector result whose fields are read one by one: vector, component kind (a field
    /// past the vector, the status of a resource read, is always 0).
    Vector(u32, Num),
    Handle(Handle),
    /// A `ResBind` constant: lower register, space, class.
    Bind(u32, u32, u8),
    /// A `ResourceProperties` constant.
    Props(u32, u32),
    /// An address in a variable, made again where it is used: base, indices, pointer type.
    Ptr(u32, Vec<u32>, u32),
    /// A ray query (its variable).
    RayQuery(u32),
}

/// A signature element's variable.
#[derive(Clone, Copy)]
struct Io {
    var: u32,
    /// Its scalar type and kind.
    scalar: u32,
    num: Num,
    /// Components (1: a scalar variable).
    cols: u32,
    /// What it is beyond a plain value.
    how: IoHow,
    /// An array (per vertex of a geometry input, a mesh output or a per-vertex attribute).
    array: bool,
    /// Its first component in a clip or cull distance array.
    first: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IoHow {
    Plain,
    /// `FragCoord`: w is 1/w.
    FragCoord,
    /// Vertex or instance index less the base: the base's variable.
    LessBase(u32),
    /// A one-element array (`SampleMask`).
    Mask,
    /// Clip or cull distances: elements of a float array.
    Distances,
    /// A boolean built-in.
    Bool,
}

struct Cx<'a> {
    m: &'a Module,
    io: &'a Interface<'a>,
    b: Builder,
    f: cfg::Func,
    /// The cfg block each module block begins in, and the one it ends in.
    first: Vec<usize>,
    last: Vec<usize>,
    cur: usize,
    vals: HashMap<V, Val>,
    /// Ids given to instructions before they were converted (a phi's value from a back edge).
    ahead: HashMap<V, u32>,
    types: HashMap<Ty, u32>,
    consts: HashMap<u32, u32>,
    globals: Vec<u32>,
    /// Every module-level variable (the entry point's interface).
    interface: Vec<u32>,
    /// Resource variables by key.
    vars: HashMap<String, u32>,
    inputs: HashMap<usize, Io>,
    outputs: HashMap<usize, Io>,
    prims: HashMap<usize, Io>,
    builtins: HashMap<u32, u32>,
    /// Function variables (ray queries), declared at the top of the entry block.
    locals: Vec<Ins>,
    phis: Vec<(usize, V)>,
    rov: bool,
    contract: bool,
    depth_written: bool,
    stencil_written: bool,
    mesh_indices: Option<u32>,
    /// The type of each instruction result.
    result_ty: HashMap<u32, u32>,
    /// Each bitcast's source and its type: a bitcast of a bitcast is made from
    /// the first source, and one back to that type is the source itself.
    casts: HashMap<u32, (u32, u32)>,
    /// Heap indices decorated `NonUniform`.
    nonuniform_ids: std::collections::HashSet<u32>,
    /// Pixel inputs read per vertex (`attributeAtVertex`).
    per_vertex: std::collections::HashSet<usize>,
}

/// Converts the module (whose `main` is block 0 on) to a SPIR-V module.
pub(crate) fn convert(m: &Module, io: &Interface<'_>) -> Result<Vec<u32>, String> {
    let mut cx = Cx {
        m,
        io,
        b: Builder::new(),
        f: cfg::Func::default(),
        first: Vec::new(),
        last: Vec::new(),
        cur: 0,
        vals: HashMap::new(),
        ahead: HashMap::new(),
        types: HashMap::new(),
        consts: HashMap::new(),
        globals: Vec::new(),
        interface: Vec::new(),
        vars: HashMap::new(),
        inputs: HashMap::new(),
        outputs: HashMap::new(),
        prims: HashMap::new(),
        builtins: HashMap::new(),
        locals: Vec::new(),
        phis: Vec::new(),
        rov: false,
        contract: std::env::var_os("LARP_SPIRV_CONTRACT").is_some_and(|v| v != "0"),
        depth_written: false,
        stencil_written: false,
        mesh_indices: None,
        result_ty: HashMap::new(),
        casts: HashMap::new(),
        nonuniform_ids: std::collections::HashSet::new(),
        per_vertex: std::collections::HashSet::new(),
    };
    cx.run()
}

impl Cx<'_> {
    fn run(&mut self) -> Result<Vec<u32>, String> {
        self.b.capability(cap::SHADER);
        let n = self.m.blocks.len();
        for _ in 0..n {
            let blk = self.f.block(&mut self.b);
            self.first.push(blk);
        }
        self.last = self.first.clone();
        for i in 0..self.m.globals.len() {
            let g = self.global(i)?;
            self.globals.push(g);
        }
        let live = self.m.live();
        // Inputs read per vertex are arrays from the first read on.
        for (i, inst) in self.m.insts.iter().enumerate() {
            if let Op::Call(_, args) = &inst.op
                && live[i]
                && args.len() > 1
                && self.m.int_value(args[0]) == Some(137)
                && let Some(k) = self.m.int_value(args[1])
            {
                self.per_vertex.insert(k as usize);
            }
        }
        for &mb in &self.order() {
            self.cur = self.first[mb];
            let blk = &self.m.blocks[mb];
            for &i in &blk.phis {
                let v = V::Inst(i);
                if !live[i as usize] {
                    continue;
                }
                let ty = self.ty(self.m.insts[i as usize].ty)?;
                let res = self.result(v);
                self.f.blocks[self.cur].phis.push(Phi {
                    ty,
                    res,
                    incoming: Vec::new(),
                });
                self.phis.push((self.cur, v));
            }
            for &i in &blk.body {
                if live[i as usize] {
                    self.inst(V::Inst(i)).map_err(|e| {
                        format!("{e} (instruction {i}: {:?})", self.m.insts[i as usize].op)
                    })?;
                }
            }
            let term = match blk.term {
                Some(Term::Br(t)) => cfg::Term::Br(self.first[t]),
                Some(Term::CondBr(c, t, e)) => {
                    cfg::Term::CondBr(self.id(c)?, self.first[t], self.first[e])
                }
                Some(Term::Ret) | None => cfg::Term::Ret,
            };
            self.f.blocks[self.cur].term = term;
            self.last[mb] = self.cur;
        }
        // the phis' values, now that every block has its last block
        for (blk, v) in std::mem::take(&mut self.phis) {
            let V::Inst(i) = v else { unreachable!() };
            let Op::Phi(incoming) = &self.m.insts[i as usize].op else {
                unreachable!()
            };
            let mut list = Vec::new();
            for &(x, from) in incoming {
                list.push((self.id(x)?, self.last[from]));
            }
            let res = self.result(v);
            let p = self.f.blocks[blk]
                .phis
                .iter_mut()
                .find(|p| p.res == res)
                .expect("phi");
            p.incoming = list;
        }
        if self.rov {
            self.interlock();
        }
        let locals = std::mem::take(&mut self.locals);
        self.f.blocks[0].body.splice(0..0, locals);
        self.f.structurize(&mut self.b)?;
        self.f.repair(&mut self.b);
        let void = self.b.ty_void();
        let fty = self.b.ty_function(void, &[]);
        let main = self.b.id();
        self.f.write(&mut self.b, main, void, fty);
        self.entry(main)?;
        Ok(std::mem::take(&mut self.b).finish())
    }

    /// The module's blocks reached from the entry, each after its dominator (reverse postorder).
    fn order(&self) -> Vec<usize> {
        let n = self.m.blocks.len();
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(&mut (b, ref mut k)) = stack.last_mut() {
            let s = self.m.successors(b);
            if *k < s.len() {
                let t = s[*k];
                *k += 1;
                if !seen[t] {
                    seen[t] = true;
                    stack.push((t, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
        post.reverse();
        post
    }

    // ---- emitting ----

    fn push(&mut self, ins: Ins) {
        if ins.res != 0 {
            self.result_ty.insert(ins.res, ins.ty);
        }
        self.f.blocks[self.cur].body.push(ins);
    }

    /// An instruction with a result, all operands ids.
    fn e(&mut self, opc: u16, ty: u32, ids: &[u32]) -> u32 {
        if opc == op::BITCAST {
            return self.bitcast(ty, ids[0]);
        }
        if let Some(r) = self.folded(opc, ty, ids) {
            return r;
        }
        let r = self.b.id();
        self.push(Ins::new(
            opc,
            ty,
            r,
            ids.iter().map(|&x| A::Id(x)).collect(),
        ));
        r
    }

    /// An integer operation on two constants of a 32-bit integer type, as a constant.
    fn folded(&mut self, opc: u16, ty: u32, ids: &[u32]) -> Option<u32> {
        let &[x, y] = ids else { return None };
        let ((tx, x), (ty_, y)) = (self.b.scalar(x)?, self.b.scalar(y)?);
        if tx != ty || ty_ != ty || ty != self.u32t() {
            return None;
        }
        let r = match opc {
            op::I_ADD => x.wrapping_add(y),
            op::I_SUB => x.wrapping_sub(y),
            op::I_MUL => x.wrapping_mul(y),
            op::BITWISE_AND => x & y,
            op::BITWISE_OR => x | y,
            op::BITWISE_XOR => x ^ y,
            // (a shift by 32 or more is undefined: left as it is)
            op::SHIFT_LEFT_LOGICAL if y < 32 => x << y,
            op::SHIFT_RIGHT_LOGICAL if y < 32 => x >> y,
            _ => return None,
        };
        Some(self.b.const_u32(ty, r))
    }

    fn bitcast(&mut self, ty: u32, x: u32) -> u32 {
        let (src, src_ty) = match self.casts.get(&x) {
            Some(&c) => c,
            None => (x, self.result_ty.get(&x).copied().unwrap_or(0)),
        };
        if src_ty == ty {
            return src;
        }
        let r = self.b.id();
        self.push(Ins::new(op::BITCAST, ty, r, vec![A::Id(src)]));
        if src_ty != 0 {
            self.casts.insert(r, (src, src_ty));
        }
        r
    }

    fn ea(&mut self, opc: u16, ty: u32, args: Vec<A>) -> u32 {
        let r = self.b.id();
        self.push(Ins::new(opc, ty, r, args));
        r
    }

    /// An instruction without a result.
    fn ev(&mut self, opc: u16, args: Vec<A>) {
        self.push(Ins::new(opc, 0, 0, args));
    }

    /// A GLSL.std.450 instruction.
    fn x(&mut self, inst: u32, ty: u32, ids: &[u32]) -> u32 {
        let u = self.u32t();
        if let &[x, y] = ids
            && matches!(inst, glsl::U_MIN | glsl::U_MAX | glsl::S_MIN | glsl::S_MAX)
            && ty == u
            && let (Some((tx, x)), Some((ty_, y))) = (self.b.scalar(x), self.b.scalar(y))
            && tx == ty
            && ty_ == ty
        {
            let r = match inst {
                glsl::U_MIN => x.min(y),
                glsl::U_MAX => x.max(y),
                glsl::S_MIN => (x as i32).min(y as i32) as u32,
                _ => (x as i32).max(y as i32) as u32,
            };
            return self.b.const_u32(ty, r);
        }
        let g = self.b.glsl();
        let mut args = vec![A::Id(g), A::Lit(inst)];
        args.extend(ids.iter().map(|&x| A::Id(x)));
        self.ea(op::EXT_INST, ty, args)
    }

    fn u32t(&mut self) -> u32 {
        self.b.ty_int(32)
    }
    fn f32t(&mut self) -> u32 {
        self.b.ty_float(32)
    }
    fn boolt(&mut self) -> u32 {
        self.b.ty_bool()
    }
    fn cu(&mut self, v: u32) -> u32 {
        let t = self.u32t();
        self.b.const_u32(t, v)
    }
    fn cf(&mut self, v: f32) -> u32 {
        let t = self.f32t();
        self.b.const_bits(t, &[v.to_bits()])
    }
    fn cb(&mut self, v: bool) -> u32 {
        let t = self.boolt();
        self.b.const_bool(t, v)
    }

    /// The scalar type of a texel kind.
    fn num_ty(&mut self, n: Num) -> u32 {
        match n {
            Num::F32 => self.f32t(),
            Num::I32 => self.b.ty_sint(32),
            Num::U32 => self.u32t(),
            Num::I64 => self.b.ty_sint(64),
            Num::U64 => self.b.ty_int(64),
        }
    }

    // ---- module types, constants and values ----

    fn ty(&mut self, t: Ty) -> Result<u32, String> {
        if let Some(&id) = self.types.get(&t) {
            return Ok(id);
        }
        let id = match self.m.types[t.0 as usize].clone() {
            TypeDef::Void => self.b.ty_void(),
            TypeDef::Int(1) => self.b.ty_bool(),
            TypeDef::Int(8) => {
                self.b.capability(cap::INT8);
                self.b.ty_int(8)
            }
            TypeDef::Int(w) => self.b.ty_int(w),
            TypeDef::Float => self.b.ty_float(32),
            TypeDef::Double => {
                self.b.capability(cap::FLOAT64);
                self.b.ty_float(64)
            }
            TypeDef::Ptr(to, space) => {
                let to = self.ty(to)?;
                self.b.ty_pointer(space_class(space), to)
            }
            TypeDef::Array(n, of) => {
                let of = self.ty(of)?;
                self.b.ty_array(of, n)
            }
            TypeDef::Struct(name, fields) => {
                return Err(format!(
                    "a value of struct type {name:?} ({} fields)",
                    fields.len()
                ));
            }
            TypeDef::Func(..) => return Err("a value of function type".into()),
        };
        self.types.insert(t, id);
        Ok(id)
    }

    fn is_float(&self, t: Ty) -> bool {
        matches!(self.m.types[t.0 as usize], TypeDef::Float | TypeDef::Double)
    }
    fn is_bool(&self, t: Ty) -> bool {
        self.m.types[t.0 as usize] == TypeDef::Int(1)
    }
    fn bits(&self, t: Ty) -> u32 {
        match self.m.types[t.0 as usize] {
            TypeDef::Int(w) => w,
            TypeDef::Float => 32,
            TypeDef::Double => 64,
            _ => 0,
        }
    }
    fn named(&self, t: Ty) -> Option<&str> {
        match &self.m.types[t.0 as usize] {
            TypeDef::Struct(Some(n), _) => Some(n),
            _ => None,
        }
    }

    fn constant(&mut self, i: u32) -> Result<Val, String> {
        let (t, c) = self.m.consts[i as usize].clone();
        match self.named(t) {
            Some("dx.types.ResBind") => {
                let Const::Aggregate(f) = c else {
                    return Err("a ResBind that is no aggregate".into());
                };
                let k = |j: usize| match self.m.consts[f[j] as usize].1 {
                    Const::Int(x) => x as u32,
                    _ => 0,
                };
                return Ok(Val::Bind(k(0), k(2), k(3) as u8));
            }
            Some("dx.types.ResourceProperties") => {
                let Const::Aggregate(f) = c else {
                    return Err("properties that are no aggregate".into());
                };
                let k = |j: usize| match self.m.consts[f[j] as usize].1 {
                    Const::Int(x) => x as u32,
                    _ => 0,
                };
                return Ok(Val::Props(k(0), k(1)));
            }
            _ => {}
        }
        Ok(Val::Id(self.const_id(i)?))
    }

    fn const_id(&mut self, i: u32) -> Result<u32, String> {
        if let Some(&id) = self.consts.get(&i) {
            return Ok(id);
        }
        let (t, c) = self.m.consts[i as usize].clone();
        let ty = self.ty(t)?;
        let id = match c {
            Const::Undef => self.b.undef(ty),
            Const::Int(x) => match self.bits(t) {
                1 => self.b.const_bool(ty, x != 0),
                64 => self.b.const_u64(ty, x as u64),
                32 => self.b.const_u32(ty, x as u32),
                w => self.b.const_bits(ty, &[(x as u32) & ((1u32 << w) - 1)]),
            },
            Const::Float(bits) => {
                if self.bits(t) == 64 {
                    let d = f64::from(f32::from_bits(bits)).to_bits();
                    self.b.const_bits(ty, &[d as u32, (d >> 32) as u32])
                } else {
                    self.b.const_bits(ty, &[bits])
                }
            }
            Const::Aggregate(parts) => {
                let mut ids = Vec::new();
                for p in parts {
                    ids.push(self.const_id(p)?);
                }
                self.b.const_composite(ty, &ids)
            }
        };
        self.consts.insert(i, id);
        Ok(id)
    }

    fn global(&mut self, i: usize) -> Result<u32, String> {
        let g = &self.m.globals[i];
        let (ty, space, init, name) = (g.ty, g.space, g.init, g.name.clone());
        let pointee = self.ty(ty)?;
        let class = if space == 3 {
            storage::WORKGROUP
        } else {
            storage::PRIVATE
        };
        let ptr = self.b.ty_pointer(class, pointee);
        let init = match init {
            Some(c) => Some(self.const_id(c)?),
            None => None,
        };
        let var = self.b.variable(ptr, class, init);
        self.b.name(var, &name);
        self.interface.push(var);
        Ok(var)
    }

    /// The id given to instruction `v`'s result (made now if a use came first).
    fn result(&mut self, v: V) -> u32 {
        if let Some(&id) = self.ahead.get(&v) {
            return id;
        }
        let id = self.b.id();
        self.ahead.insert(v, id);
        id
    }

    /// Records that `v` is `id`; where a use took an id for it already, that id copies it.
    fn set(&mut self, v: V, id: u32) -> Result<(), String> {
        if let Some(&pre) = self.ahead.get(&v)
            && pre != id
        {
            let V::Inst(i) = v else { unreachable!() };
            let ty = self.ty(self.m.insts[i as usize].ty)?;
            self.push(Ins::new(op::COPY_OBJECT, ty, pre, vec![A::Id(id)]));
            self.vals.insert(v, Val::Id(pre));
            return Ok(());
        }
        self.vals.insert(v, Val::Id(id));
        Ok(())
    }

    fn val(&mut self, v: V) -> Result<Val, String> {
        if let Some(x) = self.vals.get(&v) {
            return Ok(x.clone());
        }
        match v {
            V::Const(i) => {
                let x = self.constant(i)?;
                self.vals.insert(v, x.clone());
                Ok(x)
            }
            V::Global(i) => Ok(Val::Id(self.globals[i as usize])),
            // a value converted later: a phi's value along a back edge
            V::Inst(_) => Ok(Val::Id(self.result(v))),
            V::Func(_) => Err("a function as a value".into()),
        }
    }

    fn id(&mut self, v: V) -> Result<u32, String> {
        match self.val(v)? {
            Val::Id(x) => Ok(x),
            Val::Ptr(base, idx, ty) => {
                let mut ids = vec![base];
                ids.extend(idx);
                Ok(self.e(op::ACCESS_CHAIN, ty, &ids))
            }
            other => Err(format!("{v:?} is no plain value ({other:?})")),
        }
    }

    fn int(&self, v: V) -> Option<i64> {
        self.m.int_value(v)
    }

    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.m.consts[i as usize].1 == Const::Undef)
    }

    // ---- instructions ----

    fn inst(&mut self, v: V) -> Result<(), String> {
        let V::Inst(i) = v else { unreachable!() };
        let inst = self.m.insts[i as usize].clone();
        match inst.op {
            Op::Bin(o, a, b) => {
                let r = self.bin(o, a, b)?;
                self.set(v, r)
            }
            Op::Cast(c, a) => {
                let r = self.cast(c, a, inst.ty)?;
                self.set(v, r)
            }
            Op::Cmp(p, a, b) => {
                let r = self.cmp(p, a, b)?;
                self.set(v, r)
            }
            Op::Select(c, t, f) => {
                let ty = self.ty(inst.ty)?;
                let (c, t, f) = (self.id(c)?, self.id(t)?, self.id(f)?);
                let r = self.e(op::SELECT, ty, &[c, t, f]);
                self.set(v, r)
            }
            Op::Extract(agg, k) => {
                let r = match self.val(agg)? {
                    Val::Agg(f) => f[k as usize],
                    Val::Vector(vec, num) => {
                        let want = self.ty(inst.ty)?;
                        let field_float = self.is_float(inst.ty);
                        if k < 4 {
                            let st = self.num_ty(num);
                            let x = self.ea(op::COMPOSITE_EXTRACT, st, vec![A::Id(vec), A::Lit(k)]);
                            self.fit(x, num, want, field_float)
                        } else {
                            // a read's status: fully mapped
                            if self.is_float(inst.ty) {
                                self.cf(0.0)
                            } else {
                                self.cu(0)
                            }
                        }
                    }
                    other => return Err(format!("extractvalue from {other:?}")),
                };
                self.set(v, r)
            }
            Op::Call(fi, args) => self.call(v, fi, &args, inst.ty),
            Op::Phi(_) => unreachable!("phis are converted with their block"),
            Op::Gep(_, base, idx) => {
                let ptr = self.ty(inst.ty)?;
                let base = match self.val(base)? {
                    Val::Id(x) => x,
                    other => return Err(format!("an address in {other:?}")),
                };
                let mut ids = Vec::new();
                // the first index steps over the pointer itself: zero here
                if self.int(idx[0]) != Some(0) {
                    return Err("an address past its variable".into());
                }
                for &x in &idx[1..] {
                    ids.push(self.id(x)?);
                }
                self.vals.insert(v, Val::Ptr(base, ids, ptr));
                Ok(())
            }
            Op::Load(p) => {
                let ty = self.ty(inst.ty)?;
                let p = self.id(p)?;
                let r = self.e(op::LOAD, ty, &[p]);
                self.set(v, r)
            }
            Op::Store(p, x) => {
                let p = self.id(p)?;
                let x = self.id(x)?;
                self.ev(op::STORE, vec![A::Id(p), A::Id(x)]);
                Ok(())
            }
            Op::AtomicRmw(o, p, x) => {
                let ty = self.ty(inst.ty)?;
                let p = self.id(p)?;
                let x = self.id(x)?;
                let opc = match o {
                    Rmw::Xchg => op::ATOMIC_EXCHANGE,
                    Rmw::Add => op::ATOMIC_I_ADD,
                    Rmw::Sub => op::ATOMIC_I_SUB,
                    Rmw::And => op::ATOMIC_AND,
                    Rmw::Or => op::ATOMIC_OR,
                    Rmw::Xor => op::ATOMIC_XOR,
                    Rmw::Max => op::ATOMIC_S_MAX,
                    Rmw::Min => op::ATOMIC_S_MIN,
                    Rmw::UMax => op::ATOMIC_U_MAX,
                    Rmw::UMin => op::ATOMIC_U_MIN,
                };
                let (sc, se) = (self.cu(scope::WORKGROUP), self.cu(sem::NONE));
                let r = self.e(opc, ty, &[p, sc, se, x]);
                self.set(v, r)
            }
            Op::CmpXchg(p, expected, new) => {
                let p = self.id(p)?;
                let (cmp, new) = (self.id(expected)?, self.id(new)?);
                let u = self.u32t();
                let (sc, se) = (self.cu(scope::WORKGROUP), self.cu(sem::NONE));
                let old = self.e(op::ATOMIC_COMPARE_EXCHANGE, u, &[p, sc, se, se, new, cmp]);
                let bt = self.boolt();
                let ok = self.e(op::I_EQUAL, bt, &[old, cmp]);
                self.vals.insert(v, Val::Agg(vec![old, ok]));
                Ok(())
            }
        }
    }

    fn bin(&mut self, o: Bin, a: V, b: V) -> Result<u32, String> {
        let t = self.m.type_of(a);
        let ty = self.ty(t)?;
        let (x, y) = (self.id(a)?, self.id(b)?);
        let opc = if self.is_bool(t) {
            match o {
                Bin::And | Bin::Mul => op::LOGICAL_AND,
                Bin::Or => op::LOGICAL_OR,
                Bin::Xor | Bin::Add | Bin::Sub => op::LOGICAL_NOT_EQUAL,
                _ => return Err(format!("{o:?} of booleans")),
            }
        } else if self.is_float(t) {
            let opc = match o {
                Bin::Add => op::F_ADD,
                Bin::Sub => op::F_SUB,
                Bin::Mul => op::F_MUL,
                Bin::SDiv | Bin::UDiv => op::F_DIV,
                Bin::URem => op::F_REM,
                _ => return Err(format!("{o:?} of floats")),
            };
            let r = self.e(opc, ty, &[x, y]);
            // the console fuses only what its program fuses
            if !self.contract && matches!(o, Bin::Add | Bin::Sub | Bin::Mul) {
                self.b.decorate(r, deco::NO_CONTRACTION, &[]);
            }
            return Ok(r);
        } else {
            match o {
                Bin::Add => op::I_ADD,
                Bin::Sub => op::I_SUB,
                Bin::Mul => op::I_MUL,
                Bin::UDiv => op::U_DIV,
                Bin::SDiv => op::S_DIV,
                Bin::URem => op::U_MOD,
                Bin::Shl => op::SHIFT_LEFT_LOGICAL,
                Bin::LShr => op::SHIFT_RIGHT_LOGICAL,
                Bin::AShr => op::SHIFT_RIGHT_ARITHMETIC,
                Bin::And => op::BITWISE_AND,
                Bin::Or => op::BITWISE_OR,
                Bin::Xor => op::BITWISE_XOR,
            }
        };
        // A divisor that may be 0: D3D gives all ones for the quotient and the remainder (SPIR-V
        // leaves it undefined, and NVIDIA's compiler optimizes on that). Constant divisors need
        // nothing.
        if matches!(o, Bin::UDiv | Bin::SDiv | Bin::URem)
            && matches!(self.m.types[t.0 as usize], TypeDef::Int(8..))
            && self.m.int_value(b).is_none_or(|d| d == 0)
        {
            let bt = self.boolt();
            let zero = self.int_const(t, 0)?;
            let is0 = self.e(op::I_EQUAL, bt, &[y, zero]);
            let safe = self.int_const(t, if o == Bin::SDiv { 1 } else { -1 })?;
            let d = self.e(op::SELECT, ty, &[is0, safe, y]);
            let r = self.e(opc, ty, &[x, d]);
            let ones = self.int_const(t, -1)?;
            return Ok(self.e(op::SELECT, ty, &[is0, ones, r]));
        }
        Ok(self.e(opc, ty, &[x, y]))
    }

    fn cast(&mut self, c: Cast, a: V, to: Ty) -> Result<u32, String> {
        let from = self.m.type_of(a);
        let ty = self.ty(to)?;
        let x = self.id(a)?;
        let (fw, tw) = (self.bits(from), self.bits(to));
        Ok(match c {
            Cast::Trunc if tw == 1 => {
                let ft = self.ty(from)?;
                let one = self.int_const(from, 1)?;
                let zero = self.int_const(from, 0)?;
                let low = self.e(op::BITWISE_AND, ft, &[x, one]);
                self.e(op::I_NOT_EQUAL, ty, &[low, zero])
            }
            Cast::Trunc | Cast::ZExt | Cast::SExt if fw == 1 => {
                let one = if c == Cast::SExt {
                    self.int_const(to, -1)?
                } else {
                    self.int_const(to, 1)?
                };
                let zero = self.int_const(to, 0)?;
                self.e(op::SELECT, ty, &[x, one, zero])
            }
            Cast::Trunc | Cast::ZExt => self.e(op::U_CONVERT, ty, &[x]),
            Cast::SExt => self.e(op::S_CONVERT, ty, &[x]),
            Cast::UiToFp | Cast::SiToFp if fw == 1 => {
                let one = if c == Cast::SiToFp { -1.0 } else { 1.0 };
                let (one, zero) = (self.float_const(to, one)?, self.float_const(to, 0.0)?);
                self.e(op::SELECT, ty, &[x, one, zero])
            }
            Cast::UiToFp => self.e(op::CONVERT_U_TO_F, ty, &[x]),
            Cast::SiToFp => self.e(op::CONVERT_S_TO_F, ty, &[x]),
            Cast::FpToUi | Cast::FpToSi => self.saturate_to_int(c == Cast::FpToSi, x, from, to)?,
            Cast::Bitcast => {
                if fw != tw {
                    return Err(format!("a bitcast from {fw} to {tw} bits"));
                }
                self.e(op::BITCAST, ty, &[x])
            }
        })
    }

    fn int_const(&mut self, t: Ty, v: i64) -> Result<u32, String> {
        let ty = self.ty(t)?;
        Ok(match self.bits(t) {
            64 => self.b.const_u64(ty, v as u64),
            w => self
                .b
                .const_bits(ty, &[(v as u32) & (u32::MAX >> (32 - w.min(32)))]),
        })
    }

    fn float_const(&mut self, t: Ty, v: f64) -> Result<u32, String> {
        let ty = self.ty(t)?;
        Ok(if self.bits(t) == 64 {
            let d = v.to_bits();
            self.b.const_bits(ty, &[d as u32, (d >> 32) as u32])
        } else {
            self.b.const_bits(ty, &[(v as f32).to_bits()])
        })
    }

    /// A float to an integer as D3D converts: saturated, NaN to 0.
    fn saturate_to_int(&mut self, signed: bool, x: u32, from: Ty, to: Ty) -> Result<u32, String> {
        let ty = self.ty(to)?;
        let ft = self.ty(from)?;
        let bt = self.boolt();
        let wide = self.bits(to) == 64;
        let (lo, hi_in, top) = match (signed, wide) {
            (false, false) => (0.0, 4_294_967_040.0, 4_294_967_296.0),
            (true, false) => (-2_147_483_648.0, 2_147_483_520.0, 2_147_483_648.0),
            (false, true) => (
                0.0,
                18_446_742_974_197_923_840.0,
                18_446_744_073_709_551_616.0,
            ),
            (true, true) => (
                -9_223_372_036_854_775_808.0,
                9_223_372_036_854_774_784.0,
                9_223_372_036_854_775_808.0,
            ),
        };
        let (lo, hi_in, top) = (
            self.float_const(from, lo)?,
            self.float_const(from, hi_in)?,
            self.float_const(from, top)?,
        );
        // NMax takes the number of a NaN and a number: NaN goes to `lo`
        let a = self.x(glsl::N_MAX, ft, &[x, lo]);
        let a = self.x(glsl::N_MIN, ft, &[a, hi_in]);
        let r = self.e(
            if signed {
                op::CONVERT_F_TO_S
            } else {
                op::CONVERT_F_TO_U
            },
            ty,
            &[a],
        );
        let max = match (signed, wide) {
            (false, false) => self.int_const(to, -1)?,
            (true, false) => self.int_const(to, 0x7fff_ffff)?,
            (false, true) => self.int_const(to, -1)?,
            (true, true) => self.int_const(to, i64::MAX)?,
        };
        let over = self.e(op::F_ORD_GREATER_THAN_EQUAL, bt, &[x, top]);
        let r = self.e(op::SELECT, ty, &[over, max, r]);
        if signed {
            let nan = self.e(op::IS_NAN, bt, &[x]);
            let zero = self.int_const(to, 0)?;
            Ok(self.e(op::SELECT, ty, &[nan, zero, r]))
        } else {
            Ok(r)
        }
    }

    fn cmp(&mut self, p: u8, a: V, b: V) -> Result<u32, String> {
        let t = self.m.type_of(a);
        let bt = self.boolt();
        let (x, y) = (self.id(a)?, self.id(b)?);
        let opc = match p {
            pred::OEQ => op::F_ORD_EQUAL,
            pred::OGT => op::F_ORD_GREATER_THAN,
            pred::OGE => op::F_ORD_GREATER_THAN_EQUAL,
            pred::OLT => op::F_ORD_LESS_THAN,
            pred::OLE => op::F_ORD_LESS_THAN_EQUAL,
            pred::ONE => op::F_ORD_NOT_EQUAL,
            pred::UEQ => op::F_UNORD_EQUAL,
            pred::UGT => op::F_UNORD_GREATER_THAN,
            pred::UGE => op::F_UNORD_GREATER_THAN_EQUAL,
            pred::ULT => op::F_UNORD_LESS_THAN,
            pred::ULE => op::F_UNORD_LESS_THAN_EQUAL,
            pred::UNE => op::F_UNORD_NOT_EQUAL,
            pred::ORD | pred::UNO => {
                let (nx, ny) = (self.e(op::IS_NAN, bt, &[x]), self.e(op::IS_NAN, bt, &[y]));
                let any = self.e(op::LOGICAL_OR, bt, &[nx, ny]);
                return Ok(if p == pred::UNO {
                    any
                } else {
                    self.e(op::LOGICAL_NOT, bt, &[any])
                });
            }
            pred::EQ if self.is_bool(t) => op::LOGICAL_EQUAL,
            pred::NE if self.is_bool(t) => op::LOGICAL_NOT_EQUAL,
            pred::EQ => op::I_EQUAL,
            pred::NE => op::I_NOT_EQUAL,
            pred::IUGT => op::U_GREATER_THAN,
            pred::IUGE => op::U_GREATER_THAN_EQUAL,
            pred::IULT => op::U_LESS_THAN,
            pred::IULE => op::U_LESS_THAN_EQUAL,
            pred::SGT => op::S_GREATER_THAN,
            pred::SGE => op::S_GREATER_THAN_EQUAL,
            pred::SLT => op::S_LESS_THAN,
            pred::SLE => op::S_LESS_THAN_EQUAL,
            pred::FALSE => return Ok(self.cb(false)),
            pred::TRUE => return Ok(self.cb(true)),
            _ => return Err(format!("compare predicate {p}")),
        };
        Ok(self.e(opc, bt, &[x, y]))
    }

    /// `x` (of kind `num`) as a module value of type `want`: the same bits.
    fn fit(&mut self, x: u32, num: Num, want: u32, want_float: bool) -> u32 {
        let have = self.num_ty(num);
        if have == want {
            return x;
        }
        let bt = self.boolt();
        if want == bt {
            let zero = self.cu(0);
            let ux = if num == Num::F32 || num == Num::I32 {
                let u = self.u32t();
                self.e(op::BITCAST, u, &[x])
            } else {
                x
            };
            return self.e(op::I_NOT_EQUAL, bt, &[ux, zero]);
        }
        let _ = want_float;
        self.e(op::BITCAST, want, &[x])
    }

    // ---- dx.op calls ----

    fn call(&mut self, v: V, fi: u32, args: &[V], ret: Ty) -> Result<(), String> {
        let name = self.m.funcs[fi as usize].name.clone();
        let Some(code) = args.first().and_then(|&a| self.int(a)) else {
            return Err(format!("a call of {name}, not a dx.op"));
        };
        let a = &args[1..];
        let code = code as u32;
        match code {
            // unary float
            6..=29 | 83..=86 => {
                let t = self.ty(ret)?;
                let x = self.id(a[0])?;
                let ft = self.ty(self.m.type_of(a[0]))?;
                let bt = self.boolt();
                let r = match code {
                    6 => self.x(glsl::F_ABS, t, &[x]),
                    7 => {
                        let (z, o) = (
                            self.float_const(self.m.type_of(a[0]), 0.0)?,
                            self.float_const(self.m.type_of(a[0]), 1.0)?,
                        );
                        self.x(glsl::N_CLAMP, t, &[x, z, o])
                    }
                    8 => self.e(op::IS_NAN, t, &[x]),
                    9 => self.e(op::IS_INF, t, &[x]),
                    10 => {
                        let (n, i) = (self.e(op::IS_NAN, bt, &[x]), self.e(op::IS_INF, bt, &[x]));
                        let either = self.e(op::LOGICAL_OR, bt, &[n, i]);
                        self.e(op::LOGICAL_NOT, t, &[either])
                    }
                    11 => {
                        // normal: exponent neither 0 nor all ones
                        let u = self.u32t();
                        let bits = self.e(op::BITCAST, u, &[x]);
                        let (mask, zero, ones) =
                            (self.cu(0x7f80_0000), self.cu(0), self.cu(0x7f80_0000));
                        let e = self.e(op::BITWISE_AND, u, &[bits, mask]);
                        let nz = self.e(op::I_NOT_EQUAL, bt, &[e, zero]);
                        let nf = self.e(op::I_NOT_EQUAL, bt, &[e, ones]);
                        self.e(op::LOGICAL_AND, t, &[nz, nf])
                    }
                    12 => self.x(glsl::COS, t, &[x]),
                    13 => self.x(glsl::SIN, t, &[x]),
                    14 => self.x(glsl::TAN, t, &[x]),
                    15 => self.x(glsl::ACOS, t, &[x]),
                    16 => self.x(glsl::ASIN, t, &[x]),
                    17 => self.x(glsl::ATAN, t, &[x]),
                    18 => self.x(glsl::COSH, t, &[x]),
                    19 => self.x(glsl::SINH, t, &[x]),
                    20 => self.x(glsl::TANH, t, &[x]),
                    21 => self.x(glsl::EXP2, t, &[x]),
                    22 => self.x(glsl::FRACT, t, &[x]),
                    23 => self.x(glsl::LOG2, t, &[x]),
                    24 => self.x(glsl::SQRT, t, &[x]),
                    25 => self.x(glsl::INVERSE_SQRT, t, &[x]),
                    26 => self.x(glsl::ROUND_EVEN, t, &[x]),
                    27 => self.x(glsl::FLOOR, t, &[x]),
                    28 => self.x(glsl::CEIL, t, &[x]),
                    29 => self.x(glsl::TRUNC, t, &[x]),
                    83..=86 => {
                        self.b.capability(cap::DERIVATIVE_CONTROL);
                        let opc = [
                            op::DPDX_COARSE,
                            op::DPDY_COARSE,
                            op::DPDX_FINE,
                            op::DPDY_FINE,
                        ][(code - 83) as usize];
                        self.e(opc, t, &[x])
                    }
                    _ => unreachable!(),
                };
                let _ = ft;
                self.set(v, r)
            }
            // bits
            30..=34 => {
                let t = self.ty(ret)?;
                let x = self.id(a[0])?;
                let r = match code {
                    30 => self.e(op::BIT_REVERSE, t, &[x]),
                    31 => self.e(op::BIT_COUNT, t, &[x]),
                    32 => self.x(glsl::FIND_I_LSB, t, &[x]),
                    _ => {
                        // counted from the top bit, -1 for none
                        let msb = self.x(
                            if code == 33 {
                                glsl::FIND_U_MSB
                            } else {
                                glsl::FIND_S_MSB
                            },
                            t,
                            &[x],
                        );
                        let (none, k31) = (self.cu(u32::MAX), self.cu(31));
                        let bt = self.boolt();
                        let is_none = self.e(op::I_EQUAL, bt, &[msb, none]);
                        let from_top = self.e(op::I_SUB, t, &[k31, msb]);
                        self.e(op::SELECT, t, &[is_none, none, from_top])
                    }
                };
                self.set(v, r)
            }
            37..=40
                if self.bits(ret) == 32 && self.int(a[0]).is_some() && self.int(a[1]).is_some() =>
            {
                // (as the emitter's index clamps make them: folded)
                let (x, y) = (
                    self.int(a[0]).unwrap() as u32,
                    self.int(a[1]).unwrap() as u32,
                );
                let r = match code {
                    37 => (x as i32).max(y as i32) as u32,
                    38 => (x as i32).min(y as i32) as u32,
                    39 => x.max(y),
                    _ => x.min(y),
                };
                let r = self.cu(r);
                self.set(v, r)
            }
            35..=40 => {
                let t = self.ty(ret)?;
                let (x, y) = (self.id(a[0])?, self.id(a[1])?);
                let inst = [
                    glsl::N_MAX,
                    glsl::N_MIN,
                    glsl::S_MAX,
                    glsl::S_MIN,
                    glsl::U_MAX,
                    glsl::U_MIN,
                ][(code - 35) as usize];
                let r = self.x(inst, t, &[x, y]);
                self.set(v, r)
            }
            41..=45 => {
                // pairs: {lo, hi}, {quotient, remainder}, {sum, carry}
                let u = self.u32t();
                let (x, y) = (self.id(a[0])?, self.id(a[1])?);
                let pair = self.b.ty_struct(&[u, u]);
                let r = match code {
                    41 | 42 => {
                        let full = self.e(
                            if code == 41 {
                                op::S_MUL_EXTENDED
                            } else {
                                op::U_MUL_EXTENDED
                            },
                            pair,
                            &[x, y],
                        );
                        let lo = self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(full), A::Lit(0)]);
                        let hi = self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(full), A::Lit(1)]);
                        vec![lo, hi]
                    }
                    43 => {
                        // (by 0: all ones for both, as D3D has it; see `bin`)
                        let (bt, zero, ones) = (self.boolt(), self.cu(0), self.cu(u32::MAX));
                        let is0 = self.e(op::I_EQUAL, bt, &[y, zero]);
                        let d = self.e(op::SELECT, u, &[is0, ones, y]);
                        let q = self.e(op::U_DIV, u, &[x, d]);
                        let r = self.e(op::U_MOD, u, &[x, d]);
                        let q = self.e(op::SELECT, u, &[is0, ones, q]);
                        let r = self.e(op::SELECT, u, &[is0, ones, r]);
                        vec![q, r]
                    }
                    _ => {
                        let full = self.e(
                            if code == 44 {
                                op::I_ADD_CARRY
                            } else {
                                op::I_SUB_BORROW
                            },
                            pair,
                            &[x, y],
                        );
                        let s = self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(full), A::Lit(0)]);
                        let c = self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(full), A::Lit(1)]);
                        let bt = self.boolt();
                        let zero = self.cu(0);
                        let c = self.e(op::I_NOT_EQUAL, bt, &[c, zero]);
                        vec![s, c]
                    }
                };
                self.vals.insert(v, Val::Agg(r));
                Ok(())
            }
            46..=49 => {
                let t = self.ty(ret)?;
                let (x, y, z) = (self.id(a[0])?, self.id(a[1])?, self.id(a[2])?);
                let r = if code <= 47 {
                    // the console's fused multiply-add
                    self.x(glsl::FMA, t, &[x, y, z])
                } else {
                    let p = self.e(op::I_MUL, t, &[x, y]);
                    self.e(op::I_ADD, t, &[p, z])
                };
                self.set(v, r)
            }
            51..=53 => {
                // D3D: width and offset modulo 32, the field cut at bit 31
                let t = self.ty(ret)?;
                let (w, o, x) = (self.id(a[0])?, self.id(a[1])?, self.id(a[2])?);
                let (k31, k32) = (self.cu(31), self.cu(32));
                let w = self.e(op::BITWISE_AND, t, &[w, k31]);
                let o = self.e(op::BITWISE_AND, t, &[o, k31]);
                let room = self.e(op::I_SUB, t, &[k32, o]);
                let count = self.x(glsl::U_MIN, t, &[w, room]);
                let r = match code {
                    51 => self.e(op::BIT_FIELD_S_EXTRACT, t, &[x, o, count]),
                    52 => self.e(op::BIT_FIELD_U_EXTRACT, t, &[x, o, count]),
                    _ => {
                        let base = self.id(a[3])?;
                        self.e(op::BIT_FIELD_INSERT, t, &[base, x, o, count])
                    }
                };
                self.set(v, r)
            }
            59 => self.cbuffer_load(v, a),
            60..=65 => self.sample(v, code, a),
            66 => self.texture_load(v, a),
            67 => self.texture_store(a),
            68 => self.buffer_load(v, a),
            69 => self.buffer_store(a),
            72 => self.dimensions(v, a),
            73 | 74 => self.gather(v, code, a),
            78 | 79 => self.resource_atomic(v, code, a, ret),
            80 => {
                self.barrier(self.int(a[0]).unwrap_or(0) as u32);
                Ok(())
            }
            81 => self.lod(v, a),
            82 => self.discard(a[0]),
            93..=96 => {
                let r = self.thread_id(code, a)?;
                self.set(v, r)
            }
            97 => {
                self.ev(op::EMIT_VERTEX, vec![]);
                Ok(())
            }
            98 => {
                self.ev(op::END_PRIMITIVE, vec![]);
                Ok(())
            }
            101 => {
                let u = self.u32t();
                let v2 = self.b.ty_vector(u, 2);
                let (lo, hi) = (self.id(a[0])?, self.id(a[1])?);
                let pair = self.e(op::COMPOSITE_CONSTRUCT, v2, &[lo, hi]);
                let t = self.ty(ret)?;
                let r = self.e(op::BITCAST, t, &[pair]);
                self.set(v, r)
            }
            102 => {
                let u = self.u32t();
                let v2 = self.b.ty_vector(u, 2);
                let d = self.id(a[0])?;
                let pair = self.e(op::BITCAST, v2, &[d]);
                let lo = self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(pair), A::Lit(0)]);
                let hi = self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(pair), A::Lit(1)]);
                self.vals.insert(v, Val::Agg(vec![lo, hi]));
                Ok(())
            }
            108 => {
                self.b.capability(cap::GEOMETRY);
                let r = self.load_builtin(builtin::PRIMITIVE_ID, Num::U32)?;
                self.set(v, r)
            }
            110..=123 | 135 | 136 => self.wave(v, code, a, ret),
            130 => {
                let f = self.f32t();
                let v2 = self.b.ty_vector(f, 2);
                let x = self.id(a[0])?;
                let z = self.cf(0.0);
                let pair = self.e(op::COMPOSITE_CONSTRUCT, v2, &[x, z]);
                let u = self.u32t();
                let r = self.x(glsl::PACK_HALF_2X16, u, &[pair]);
                self.set(v, r)
            }
            131 => {
                let f = self.f32t();
                let v2 = self.b.ty_vector(f, 2);
                let x = self.id(a[0])?;
                let pair = self.x(glsl::UNPACK_HALF_2X16, v2, &[x]);
                let r = self.ea(op::COMPOSITE_EXTRACT, f, vec![A::Id(pair), A::Lit(0)]);
                self.set(v, r)
            }
            4 | 137 => {
                let r = self.load_input(code, a, ret)?;
                self.set(v, r)
            }
            5 | 171 | 172 => self.store_output(code, a),
            139 => self.raw_load(v, a, ret),
            140 => self.raw_store(a),
            168 => {
                let (nv, np) = (self.id(a[0])?, self.id(a[1])?);
                self.ev(op::SET_MESH_OUTPUTS, vec![A::Id(nv), A::Id(np)]);
                Ok(())
            }
            169 => self.emit_indices(a),
            // 213 is GeometryIndex, a raytracing shader's, not a ray query's.
            178..=212 | 214 | 215 => self.ray_query(v, code, a, ret),
            216 => {
                // annotateHandle: the handle with its properties
                let Val::Handle(mut h) = self.val(a[0])? else {
                    return Err("annotation of a non-handle".into());
                };
                let Val::Props(p0, p1) = self.val(a[1])? else {
                    return Err("annotation without properties".into());
                };
                h.kind = p0 as u8;
                h.uav = p0 & 0x1000 != 0;
                h.rov = p0 & 0x2000 != 0;
                h.comp = p1 as u8;
                h.size = if matches!(h.kind, 12 | 13) { p1 } else { 0 };
                if h.rov {
                    self.rov = true;
                }
                self.vals.insert(v, Val::Handle(h));
                Ok(())
            }
            217 => {
                let Val::Bind(reg, space, class) = self.val(a[0])? else {
                    return Err("a binding that is no constant".into());
                };
                let reg = self.int(a[1]).map_or(reg, |r| r as u32);
                let h = Handle {
                    res: Res::Bind { space, reg, class },
                    kind: 0,
                    uav: class == 1,
                    rov: false,
                    comp: 0,
                    size: 0,
                };
                self.vals.insert(v, Val::Handle(h));
                Ok(())
            }
            218 => {
                let index = self.id(a[0])?;
                let sampler = self.int(a[1]).is_some_and(|x| x != 0);
                let nonuniform = self.int(a[2]).is_some_and(|x| x != 0);
                let h = Handle {
                    res: Res::Heap {
                        index,
                        sampler,
                        nonuniform,
                    },
                    kind: if sampler { 14 } else { 0 },
                    uav: false,
                    rov: false,
                    comp: 0,
                    size: 0,
                };
                self.vals.insert(v, Val::Handle(h));
                Ok(())
            }
            221 => {
                self.b.capability(cap::DEMOTE_TO_HELPER_INVOCATION);
                let bt = self.boolt();
                let r = self.e(op::IS_HELPER_INVOCATION, bt, &[]);
                self.set(v, r)
            }
            _ => Err(format!("dx.op {code} ({name}) has no SPIR-V form yet")),
        }
    }

    // ---- resources ----

    fn handle(&mut self, h: V) -> Result<Handle, String> {
        match self.val(h)? {
            Val::Handle(h) => Ok(h),
            other => Err(format!("{other:?} used as a handle")),
        }
    }

    /// Set and binding of a handle's descriptor. The pixel stage's user data (`b0, space0`) is
    /// at [`PIXEL_USER_DATA_BINDING`]: on D3D12 each stage has a root parameter of its own for
    /// it, so a pipeline's stages read different user data.
    fn binding(&self, h: &Handle) -> (u32, u32) {
        match h.res {
            Res::Bind {
                space: 0,
                reg: 0,
                class: 2,
            } if matches!(self.io.stage, Stage::Pixel) => (0, PIXEL_USER_DATA_BINDING),
            Res::Bind { space, reg, class } => {
                let shift =
                    [SHIFT_SRV, SHIFT_UAV, SHIFT_CBV, SHIFT_SAMPLER][usize::from(class.min(3))];
                let pixel = if matches!(self.io.stage, Stage::Pixel) {
                    PIXEL_SHIFT
                } else {
                    0
                };
                (space, reg + shift + pixel)
            }
            Res::Heap { sampler: true, .. } => (SAMPLER_HEAP_SET, 0),
            Res::Heap { .. } => (VIEW_HEAP_SET, 0),
        }
    }

    /// The variable of descriptors of type `ty` (an array over the heap's binding for a heap
    /// handle), made once per key.
    fn descriptor_var(
        &mut self,
        h: &Handle,
        key: &str,
        ty: u32,
        class: u32,
        readonly: bool,
    ) -> u32 {
        let (set, binding) = self.binding(h);
        let heap = matches!(h.res, Res::Heap { .. });
        let key = format!("{key} {set} {binding} {heap} {readonly}");
        if let Some(&v) = self.vars.get(&key) {
            return v;
        }
        let pointee = if heap {
            self.b.capability(cap::RUNTIME_DESCRIPTOR_ARRAY);
            self.b.ty_runtime_array(ty, 0)
        } else {
            ty
        };
        let ptr = self.b.ty_pointer(class, pointee);
        let var = self.b.variable(ptr, class, None);
        self.b.decorate(var, deco::DESCRIPTOR_SET, &[set]);
        self.b.decorate(var, deco::BINDING, &[binding]);
        if readonly {
            self.b.decorate(var, deco::NON_WRITABLE, &[]);
        }
        if h.rov || (h.uav && matches!(h.kind, 11 | 12)) {
            // coherence across the group's lanes is what the console's UAVs give
            self.b.decorate(var, deco::COHERENT, &[]);
        }
        self.b.name(var, &key);
        self.interface.push(var);
        self.vars.insert(key, var);
        var
    }

    /// A pointer to a handle's descriptor (an element of the heap's array for a heap handle).
    fn descriptor_ptr(
        &mut self,
        h: &Handle,
        var: u32,
        class: u32,
        ty: u32,
        nonuniform_cap: u32,
    ) -> u32 {
        match h.res {
            Res::Heap {
                index, nonuniform, ..
            } => {
                let ptr = self.b.ty_pointer(class, ty);
                let p = self.e(op::ACCESS_CHAIN, ptr, &[var, index]);
                if nonuniform {
                    self.b.capability(cap::SHADER_NON_UNIFORM);
                    self.b.capability(nonuniform_cap);
                    // (the pointer's decoration is what Vulkan reads; the index's, once, for tools)
                    if self.nonuniform_ids.insert(index) {
                        self.b.decorate(index, deco::NON_UNIFORM, &[]);
                    }
                    self.b.decorate(p, deco::NON_UNIFORM, &[]);
                }
                p
            }
            Res::Bind { .. } => var,
        }
    }

    fn nonuniform(&mut self, h: &Handle, id: u32) {
        if let Res::Heap {
            nonuniform: true, ..
        } = h.res
        {
            self.b.decorate(id, deco::NON_UNIFORM, &[]);
        }
    }

    /// A pointer to dword `word` of a raw or structured buffer.
    fn word_ptr(&mut self, h: &Handle, word: u32) -> u32 {
        let u = self.u32t();
        let rta = self.b.ty_runtime_array(u, 4);
        let block = self.b.named_struct("Words", &[rta], |b, id| {
            b.decorate(id, deco::BLOCK, &[]);
            b.member_decorate(id, 0, deco::OFFSET, &[0]);
        });
        let var = self.descriptor_var(h, "words", block, storage::STORAGE_BUFFER, !h.uav);
        let base = self.descriptor_ptr(
            h,
            var,
            storage::STORAGE_BUFFER,
            block,
            cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        );
        let pu = self.b.ty_pointer(storage::STORAGE_BUFFER, u);
        let zero = self.cu(0);
        let p = self.e(op::ACCESS_CHAIN, pu, &[base, zero, word]);
        self.nonuniform(h, p);
        p
    }

    /// Dwords in a raw or structured buffer.
    fn word_count(&mut self, h: &Handle) -> u32 {
        let u = self.u32t();
        let rta = self.b.ty_runtime_array(u, 4);
        let block = self.b.named_struct("Words", &[rta], |b, id| {
            b.decorate(id, deco::BLOCK, &[]);
            b.member_decorate(id, 0, deco::OFFSET, &[0]);
        });
        let var = self.descriptor_var(h, "words", block, storage::STORAGE_BUFFER, !h.uav);
        let base = self.descriptor_ptr(
            h,
            var,
            storage::STORAGE_BUFFER,
            block,
            cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        );
        self.ea(op::ARRAY_LENGTH, u, vec![A::Id(base), A::Lit(0)])
    }

    /// The dword index of byte `byte` (and element offset) of a raw or structured buffer.
    fn dword_of(&mut self, h: &Handle, index: V, offset: V) -> Result<u32, String> {
        let u = self.u32t();
        let i = self.id(index)?;
        let byte = if h.kind == 12 && !self.is_undef(offset) {
            let stride = self.cu(h.size);
            let at = self.e(op::I_MUL, u, &[i, stride]);
            let o = self.id(offset)?;
            self.e(op::I_ADD, u, &[at, o])
        } else {
            i
        };
        let two = self.cu(2);
        Ok(self.e(op::SHIFT_RIGHT_LOGICAL, u, &[byte, two]))
    }

    fn texel_num(h: &Handle) -> Num {
        match h.comp {
            4 => Num::I32,
            5 => Num::U32,
            6 => Num::I64,
            7 => Num::U64,
            _ => Num::F32,
        }
    }

    fn img(h: &Handle) -> Result<Img, String> {
        let (dim, arrayed, ms, coords, offsets) = match h.kind {
            1 => (0, false, false, 1, 1),
            2 => (1, false, false, 2, 2),
            3 => (1, false, true, 2, 2),
            4 => (2, false, false, 3, 3),
            5 => (3, false, false, 3, 0),
            6 => (0, true, false, 2, 1),
            7 => (1, true, false, 3, 2),
            8 => (1, true, true, 3, 2),
            9 => (3, true, false, 4, 0),
            10 => (5, false, false, 1, 0),
            k => return Err(format!("resource kind {k} used as an image")),
        };
        Ok(Img {
            dim,
            arrayed,
            ms,
            coords,
            offsets,
        })
    }

    /// A handle's image type; `atomic` declares the format Vulkan wants of an image that atomics
    /// address (`R32ui`, `R32i`, `R32f`, `R64ui` or `R64i`, by the texel type), where it is
    /// unknown otherwise.
    fn image_type(&mut self, h: &Handle, atomic: bool) -> Result<(u32, Img, Num), String> {
        let img = Self::img(h)?;
        let num = Self::texel_num(h);
        let st = self.num_ty(num);
        if matches!(num, Num::I64 | Num::U64) {
            self.b.capability(cap::INT64_IMAGE_EXT);
            self.b.extension("SPV_EXT_shader_image_int64");
        }
        match (img.dim, h.uav) {
            (0, false) => self.b.capability(cap::SAMPLED_1D),
            (0, true) => self.b.capability(cap::IMAGE_1D),
            (5, false) => self.b.capability(cap::SAMPLED_BUFFER),
            (5, true) => self.b.capability(cap::IMAGE_BUFFER),
            (3, _) if img.arrayed => self.b.capability(cap::IMAGE_CUBE_ARRAY),
            _ => {}
        }
        if h.uav {
            self.b.capability(cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            self.b.capability(cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            if img.ms {
                self.b.capability(cap::STORAGE_IMAGE_MULTISAMPLE);
                if img.arrayed {
                    self.b.capability(cap::IMAGE_MS_ARRAY);
                }
            }
        }
        let t = self.b.ty_image(
            st,
            img.dim,
            2,
            u32::from(img.arrayed),
            u32::from(img.ms),
            if h.uav { 2 } else { 1 },
            if atomic {
                match num {
                    Num::F32 => 3,
                    Num::I32 => 24,
                    Num::U32 => 33,
                    Num::U64 => 40,
                    Num::I64 => 41,
                }
            } else {
                0
            },
        );
        Ok((t, img, num))
    }

    /// A pointer to a handle's image (see [`Self::image_type`] for `atomic`).
    fn image_ptr(&mut self, h: &Handle, atomic: bool) -> Result<(u32, u32, Img, Num), String> {
        let (t, img, num) = self.image_type(h, atomic)?;
        let key = format!("image {t}");
        let var = self.descriptor_var(h, &key, t, storage::UNIFORM_CONSTANT, false);
        let cap_nu = match (img.dim, h.uav) {
            (5, false) => cap::UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            (5, true) => cap::STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            (_, false) => cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
            (_, true) => cap::STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        };
        let p = self.descriptor_ptr(h, var, storage::UNIFORM_CONSTANT, t, cap_nu);
        Ok((p, t, img, num))
    }

    /// A handle's image, loaded here.
    fn image(&mut self, h: &Handle) -> Result<(u32, u32, Img, Num), String> {
        let (p, t, img, num) = self.image_ptr(h, false)?;
        let i = self.e(op::LOAD, t, &[p]);
        self.nonuniform(h, i);
        Ok((i, t, img, num))
    }

    fn sampler(&mut self, s: V) -> Result<u32, String> {
        let h = self.handle(s)?;
        let t = self.b.ty_sampler();
        let var = self.descriptor_var(&h, "sampler", t, storage::UNIFORM_CONSTANT, false);
        let p = self.descriptor_ptr(
            &h,
            var,
            storage::UNIFORM_CONSTANT,
            t,
            cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        );
        let x = self.e(op::LOAD, t, &[p]);
        self.nonuniform(&h, x);
        Ok(x)
    }

    /// A vector of the first `n` of `vals` (a scalar for one); undefined values count as 0.
    fn vector(&mut self, scalar: u32, vals: &[V], n: u32) -> Result<u32, String> {
        let mut ids = Vec::new();
        for &x in &vals[..n as usize] {
            ids.push(if self.is_undef(x) {
                self.b.const_null(scalar)
            } else {
                self.id(x)?
            });
        }
        if n == 1 {
            return Ok(ids[0]);
        }
        let vt = self.b.ty_vector(scalar, n);
        Ok(self.e(op::COMPOSITE_CONSTRUCT, vt, &ids))
    }

    /// Whether the first `n` of `vals` are offsets known only when the program runs.
    fn offsets_dynamic(&self, vals: &[V], n: u32) -> bool {
        vals[..n as usize]
            .iter()
            .any(|&x| !self.is_undef(x) && self.int(x).is_none())
    }

    /// The first `n` of the `total` components of `v` (of `scalar`s).
    fn prefix(&mut self, v: u32, scalar: u32, total: u32, n: u32) -> u32 {
        if n == total {
            v
        } else if n == 1 {
            self.ea(op::COMPOSITE_EXTRACT, scalar, vec![A::Id(v), A::Lit(0)])
        } else {
            let vt = self.b.ty_vector(scalar, n);
            let mut args = vec![A::Id(v), A::Id(v)];
            args.extend((0..n).map(A::Lit));
            self.ea(op::VECTOR_SHUFFLE, vt, args)
        }
    }

    /// The level of detail gradients `dx` and `dy` select on `image` (as the card computes it,
    /// from the longer of the two in texels of level 0).
    fn grad_level(&mut self, image: u32, img: &Img, dx: u32, dy: u32) -> u32 {
        self.b.capability(cap::IMAGE_QUERY);
        let (f, u) = (self.f32t(), self.u32t());
        let n = img.coords - u32::from(img.arrayed);
        let zero = self.cu(0);
        let size = self.size_at(image, img, zero);
        let size = self.prefix(size, u, img.coords, n);
        let ft = if n == 1 { f } else { self.b.ty_vector(f, n) };
        let size = self.e(op::CONVERT_U_TO_F, ft, &[size]);
        let sx = self.e(op::F_MUL, ft, &[dx, size]);
        let sy = self.e(op::F_MUL, ft, &[dy, size]);
        let lx = self.x(glsl::LENGTH, f, &[sx]);
        let ly = self.x(glsl::LENGTH, f, &[sy]);
        let rho = self.x(glsl::F_MAX, f, &[lx, ly]);
        self.x(glsl::LOG2, f, &[rho])
    }

    /// `ImageQuerySizeLod` of a sampled image that is no cube: one component per coordinate.
    fn size_at(&mut self, image: u32, img: &Img, level: u32) -> u32 {
        let u = self.u32t();
        let st = if img.coords == 1 { u } else { self.b.ty_vector(u, img.coords) };
        self.e(op::IMAGE_QUERY_SIZE_LOD, st, &[image, level])
    }

    /// `coord` moved by the texel offsets `offs` of the level nearest `level`, within the
    /// image's levels.
    fn offset_coord(
        &mut self,
        image: u32,
        img: &Img,
        coord: u32,
        offs: &[V],
        level: u32,
    ) -> Result<u32, String> {
        self.b.capability(cap::IMAGE_QUERY);
        let (f, u, i) = (self.f32t(), self.u32t(), self.b.ty_sint(32));
        let near = self.x(glsl::ROUND_EVEN, f, &[level]);
        let fz = self.cf(0.0);
        let near = self.x(glsl::F_MAX, f, &[near, fz]);
        let near = self.e(op::CONVERT_F_TO_U, u, &[near]);
        let levels = self.e(op::IMAGE_QUERY_LEVELS, u, &[image]);
        let one = self.cu(1);
        let top = self.e(op::I_SUB, u, &[levels, one]);
        let near = self.x(glsl::U_MIN, u, &[near, top]);
        let size = self.size_at(image, img, near);
        let mut coord = coord;
        for (k, &o) in offs[..img.offsets as usize].iter().enumerate() {
            if self.is_undef(o) || self.int(o) == Some(0) {
                continue;
            }
            let k = k as u32;
            let sk = if img.coords == 1 {
                size
            } else {
                self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(size), A::Lit(k)])
            };
            let sk = self.e(op::CONVERT_U_TO_F, f, &[sk]);
            let o = self.id(o)?;
            let o = self.e(op::BITCAST, i, &[o]);
            let o = self.e(op::CONVERT_S_TO_F, f, &[o]);
            let d = self.e(op::F_DIV, f, &[o, sk]);
            if img.coords == 1 {
                coord = self.e(op::F_ADD, f, &[coord, d]);
            } else {
                let ck = self.ea(op::COMPOSITE_EXTRACT, f, vec![A::Id(coord), A::Lit(k)]);
                let ck = self.e(op::F_ADD, f, &[ck, d]);
                let vt = self.b.ty_vector(f, img.coords);
                coord = self.ea(op::COMPOSITE_INSERT, vt, vec![A::Id(ck), A::Id(coord), A::Lit(k)]);
            }
        }
        Ok(coord)
    }

    /// Image operands for offsets: constant ones as `ConstOffset`, others as `Offset`.
    fn offsets(
        &mut self,
        vals: &[V],
        n: u32,
        mask: &mut u32,
        args: &mut Vec<A>,
    ) -> Result<(), String> {
        if n == 0
            || vals[..n as usize]
                .iter()
                .all(|&x| self.is_undef(x) || self.int(x) == Some(0))
        {
            return Ok(());
        }
        let it = self.b.ty_sint(32);
        let all_const = vals[..n as usize]
            .iter()
            .all(|&x| self.is_undef(x) || self.int(x).is_some());
        let comps: Vec<u32> = if all_const {
            vals[..n as usize]
                .iter()
                .map(|&x| {
                    let k = self.int(x).unwrap_or(0) as u32;
                    self.b.const_bits(it, &[k])
                })
                .collect()
        } else {
            let mut c = Vec::new();
            for &x in &vals[..n as usize] {
                let u = if self.is_undef(x) {
                    self.cu(0)
                } else {
                    self.id(x)?
                };
                c.push(self.e(op::BITCAST, it, &[u]));
            }
            c
        };
        let o = if n == 1 {
            comps[0]
        } else {
            let vt = self.b.ty_vector(it, n);
            if all_const {
                self.b.const_composite(vt, &comps)
            } else {
                self.e(op::COMPOSITE_CONSTRUCT, vt, &comps)
            }
        };
        if all_const {
            *mask |= 0x8;
        } else {
            self.b.capability(cap::IMAGE_GATHER_EXTENDED);
            *mask |= 0x10;
        }
        args.push(A::Id(o));
        Ok(())
    }

    fn cbuffer_load(&mut self, v: V, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        let row = self.id(a[1])?;
        let u = self.u32t();
        let u4 = self.b.ty_vector(u, 4);
        let rows = match h.res {
            Res::Bind {
                space: 0,
                reg: 0,
                class: 2,
            } => (self.io.user_data_bytes.div_ceil(16)).max(1),
            _ => h.size.div_ceil(16).clamp(1, 4096),
        };
        let arr = self.b.ty_strided_array(u4, rows, 16);
        let block = self
            .b
            .named_struct(&format!("Rows{rows}"), &[arr], |b, id| {
                b.decorate(id, deco::BLOCK, &[]);
                b.member_decorate(id, 0, deco::OFFSET, &[0]);
            });
        let var = self.descriptor_var(&h, &format!("rows{rows}"), block, storage::UNIFORM, false);
        let base = self.descriptor_ptr(
            &h,
            var,
            storage::UNIFORM,
            block,
            cap::UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        );
        let pu4 = self.b.ty_pointer(storage::UNIFORM, u4);
        let zero = self.cu(0);
        let p = self.e(op::ACCESS_CHAIN, pu4, &[base, zero, row]);
        self.nonuniform(&h, p);
        let x = self.e(op::LOAD, u4, &[p]);
        self.vals.insert(v, Val::Vector(x, Num::U32));
        Ok(())
    }

    fn sample(&mut self, v: V, code: u32, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        if matches!(code, 64 | 65) && Self::img(&h)?.dim == 2 {
            return Err("a comparison sample of a 3D image".into());
        }
        let (image, it, img, num) = self.image(&h)?;
        let s = self.sampler(a[1])?;
        let sit = self.b.ty_sampled_image(it);
        let si = self.e(op::SAMPLED_IMAGE, sit, &[image, s]);
        self.nonuniform(&h, si);
        let f = self.f32t();
        let mut coord = self.vector(f, &a[2..6], img.coords)?;
        let mut mask = 0u32;
        let mut ops: Vec<A> = Vec::new();
        let mut grads = None;
        let rest = &a[9..];
        let dref = matches!(code, 64 | 65);
        let (opc, dref_id) = match code {
            60 => (op::IMAGE_SAMPLE_IMPLICIT_LOD, None),
            61 => {
                mask |= 0x1;
                ops.push(A::Id(self.id(rest[0])?));
                (op::IMAGE_SAMPLE_IMPLICIT_LOD, None)
            }
            62 => {
                mask |= 0x2;
                ops.push(A::Id(self.id(rest[0])?));
                (op::IMAGE_SAMPLE_EXPLICIT_LOD, None)
            }
            63 => {
                mask |= 0x4;
                let n = img.coords - u32::from(img.arrayed);
                let dx = self.vector(f, &rest[0..3], n)?;
                let dy = self.vector(f, &rest[3..6], n)?;
                ops.push(A::Id(dx));
                ops.push(A::Id(dy));
                grads = Some((dx, dy));
                (op::IMAGE_SAMPLE_EXPLICIT_LOD, None)
            }
            64 => (op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD, Some(self.id(rest[0])?)),
            _ => {
                mask |= 0x2;
                let z = self.cf(0.0);
                ops.push(A::Id(z));
                (op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, Some(self.id(rest[0])?))
            }
        };
        let offs = &a[6..9];
        if self.offsets_dynamic(offs, img.offsets) {
            // Vulkan takes offsets known only when the program runs on gathers alone (before
            // VK_KHR_maintenance8): they move the coordinates by whole texels of the level
            // sampled instead (the nearer level, where two are filtered).
            let level = match (code, grads) {
                (62, _) => self.id(rest[0])?,
                (65, _) => self.cf(0.0),
                (_, Some((dx, dy))) => self.grad_level(image, &img, dx, dy),
                _ => {
                    self.b.capability(cap::IMAGE_QUERY);
                    let n = img.coords - u32::from(img.arrayed);
                    let c = self.prefix(coord, f, img.coords, n);
                    let v2 = self.b.ty_vector(f, 2);
                    let q = self.e(op::IMAGE_QUERY_LOD, v2, &[si, c]);
                    let l = self.ea(op::COMPOSITE_EXTRACT, f, vec![A::Id(q), A::Lit(0)]);
                    if code == 61 {
                        let bias = self.id(rest[0])?;
                        self.e(op::F_ADD, f, &[l, bias])
                    } else {
                        l
                    }
                }
            };
            coord = self.offset_coord(image, &img, coord, offs, level)?;
        } else {
            self.offsets(offs, img.offsets, &mut mask, &mut ops)?;
        }
        // the minimum level of detail (clamp), where given
        let clamp = match code {
            60 => rest.first(),
            61 | 64 => rest.get(1),
            63 => rest.get(6),
            _ => None,
        };
        if let Some(&c) = clamp
            && !self.is_undef(c)
        {
            self.b.capability(cap::MIN_LOD);
            mask |= 0x80;
            ops.push(A::Id(self.id(c)?));
        }
        let st = self.num_ty(num);
        let rt = if dref { st } else { self.b.ty_vector(st, 4) };
        let mut args = vec![A::Id(si), A::Id(coord)];
        args.extend(dref_id.map(A::Id));
        if mask != 0 {
            args.push(A::Lit(mask));
            args.extend(ops);
        }
        let r = self.ea(opc, rt, args);
        self.nonuniform(&h, r);
        if dref {
            let f = self.f32t();
            let r = self.fit(r, num, f, true);
            let zf = self.b.const_null(f);
            let status = self.cu(0);
            self.vals.insert(v, Val::Agg(vec![r, zf, zf, zf, status]));
        } else {
            self.vals.insert(v, Val::Vector(r, num));
        }
        Ok(())
    }

    fn texture_load(&mut self, v: V, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        let (image, _, img, num) = self.image(&h)?;
        let u = self.u32t();
        let mut coord = self.vector(u, &a[2..5], img.coords)?;
        // offsets add to the coordinates (exact for loads)
        let n_off = img.coords - u32::from(img.arrayed);
        let offs: Vec<V> = a[5..8].to_vec();
        if n_off > 0
            && !offs[..n_off as usize]
                .iter()
                .all(|&x| self.is_undef(x) || self.int(x) == Some(0))
        {
            let mut parts = Vec::new();
            for k in 0..img.coords as usize {
                parts.push(if k < n_off as usize { offs[k] } else { offs[0] });
            }
            let mut o = Vec::new();
            for (k, &x) in parts.iter().enumerate() {
                o.push(if k >= n_off as usize || self.is_undef(x) {
                    self.cu(0)
                } else {
                    self.id(x)?
                });
            }
            let off = if img.coords == 1 {
                o[0]
            } else {
                let vt = self.b.ty_vector(u, img.coords);
                self.e(op::COMPOSITE_CONSTRUCT, vt, &o)
            };
            let ct = if img.coords == 1 {
                u
            } else {
                self.b.ty_vector(u, img.coords)
            };
            coord = self.e(op::I_ADD, ct, &[coord, off]);
        }
        let st = self.num_ty(num);
        let rt = self.b.ty_vector(st, 4);
        let r = if h.uav {
            let mut args = vec![A::Id(image), A::Id(coord)];
            if img.ms {
                args.push(A::Lit(0x40));
                args.push(A::Id(self.id(a[1])?));
            }
            self.ea(op::IMAGE_READ, rt, args)
        } else {
            let mut args = vec![A::Id(image), A::Id(coord)];
            if img.dim != 5 {
                let mip = if self.is_undef(a[1]) {
                    self.cu(0)
                } else {
                    self.id(a[1])?
                };
                args.push(A::Lit(if img.ms { 0x40 } else { 0x2 }));
                args.push(A::Id(mip));
            }
            self.ea(op::IMAGE_FETCH, rt, args)
        };
        self.nonuniform(&h, r);
        self.vals.insert(v, Val::Vector(r, num));
        Ok(())
    }

    fn texel(&mut self, num: Num, vals: &[V]) -> Result<u32, String> {
        let st = self.num_ty(num);
        let mut ids = Vec::new();
        for &x in vals {
            let id = if self.is_undef(x) {
                self.b.const_null(st)
            } else {
                let t = self.m.type_of(x);
                let mt = self.ty(t)?;
                let xi = self.id(x)?;
                if mt == st {
                    xi
                } else {
                    self.e(op::BITCAST, st, &[xi])
                }
            };
            ids.push(id);
        }
        let vt = self.b.ty_vector(st, 4);
        Ok(self.e(op::COMPOSITE_CONSTRUCT, vt, &ids))
    }

    fn texture_store(&mut self, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        let (image, _, img, num) = self.image(&h)?;
        let u = self.u32t();
        let coord = self.vector(u, &a[1..4], img.coords)?;
        let texel = self.texel(num, &a[4..8])?;
        self.ev(
            op::IMAGE_WRITE,
            vec![A::Id(image), A::Id(coord), A::Id(texel)],
        );
        Ok(())
    }

    fn buffer_load(&mut self, v: V, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        if matches!(h.kind, 11 | 12) {
            let dw = self.dword_of(&h, a[1], a[2])?;
            return self.words_load(v, &h, dw, 0xf, self.m.type_of(v));
        }
        let (image, _, _, num) = self.image(&h)?;
        let i = self.id(a[1])?;
        let st = self.num_ty(num);
        let rt = self.b.ty_vector(st, 4);
        let r = self.e(
            if h.uav {
                op::IMAGE_READ
            } else {
                op::IMAGE_FETCH
            },
            rt,
            &[image, i],
        );
        self.nonuniform(&h, r);
        self.vals.insert(v, Val::Vector(r, num));
        Ok(())
    }

    /// Loads the dwords at `dw` + k for the bits of `mask`, as the struct type of `v`.
    fn words_load(&mut self, v: V, h: &Handle, dw: u32, mask: u32, ty: Ty) -> Result<(), String> {
        let float = match &self.m.types[ty.0 as usize] {
            TypeDef::Struct(_, f) => self.is_float(f[0]),
            _ => false,
        };
        let u = self.u32t();
        let f = self.f32t();
        let mut fields = Vec::new();
        for k in 0..4u32 {
            let x = if mask >> k & 1 != 0 {
                let at = if k == 0 {
                    dw
                } else {
                    let kk = self.cu(k);
                    self.e(op::I_ADD, u, &[dw, kk])
                };
                let p = self.word_ptr(h, at);
                let w = self.e(op::LOAD, u, &[p]);
                self.nonuniform(h, w);
                if float {
                    self.e(op::BITCAST, f, &[w])
                } else {
                    w
                }
            } else if float {
                self.b.undef(f)
            } else {
                self.b.undef(u)
            };
            fields.push(x);
        }
        fields.push(self.cu(0));
        self.vals.insert(v, Val::Agg(fields));
        Ok(())
    }

    fn words_store(&mut self, h: &Handle, dw: u32, vals: &[V], mask: u32) -> Result<(), String> {
        let u = self.u32t();
        for (k, &x) in vals.iter().enumerate() {
            if mask >> k & 1 == 0 || self.is_undef(x) {
                continue;
            }
            let at = if k == 0 {
                dw
            } else {
                let kk = self.cu(k as u32);
                self.e(op::I_ADD, u, &[dw, kk])
            };
            let p = self.word_ptr(h, at);
            let mut w = self.id(x)?;
            if self.is_float(self.m.type_of(x)) {
                w = self.e(op::BITCAST, u, &[w]);
            }
            self.ev(op::STORE, vec![A::Id(p), A::Id(w)]);
        }
        Ok(())
    }

    fn buffer_store(&mut self, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        let mask = self.int(a[7]).unwrap_or(0xf) as u32;
        if matches!(h.kind, 11 | 12) {
            let dw = self.dword_of(&h, a[1], a[2])?;
            return self.words_store(&h, dw, &a[3..7], mask);
        }
        let (image, _, _, num) = self.image(&h)?;
        let i = self.id(a[1])?;
        let texel = self.texel(num, &a[3..7])?;
        self.ev(op::IMAGE_WRITE, vec![A::Id(image), A::Id(i), A::Id(texel)]);
        Ok(())
    }

    fn raw_load(&mut self, v: V, a: &[V], ret: Ty) -> Result<(), String> {
        let h = self.handle(a[0])?;
        let mask = self.int(a[3]).unwrap_or(0xf) as u32;
        let dw = self.dword_of(&h, a[1], a[2])?;
        self.words_load(v, &h, dw, mask, ret)
    }

    fn raw_store(&mut self, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        let mask = self.int(a[7]).unwrap_or(0xf) as u32;
        let dw = self.dword_of(&h, a[1], a[2])?;
        self.words_store(&h, dw, &a[3..7], mask)
    }

    fn dimensions(&mut self, v: V, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        let u = self.u32t();
        let undef = self.b.undef(u);
        let fields = match h.kind {
            11 | 12 => {
                let words = self.word_count(&h);
                let bytes = {
                    let four = self.cu(4);
                    self.e(op::I_MUL, u, &[words, four])
                };
                let n = if h.kind == 12 && h.size != 0 {
                    let s = self.cu(h.size);
                    self.e(op::U_DIV, u, &[bytes, s])
                } else {
                    bytes
                };
                vec![n, undef, undef, undef]
            }
            _ => {
                self.b.capability(cap::IMAGE_QUERY);
                let (image, _, img, _) = self.image(&h)?;
                let n = img.coords - u32::from(img.dim == 3 && !img.arrayed);
                // a cube's coordinates are 3 but its size 2 (3 with layers: cubes)
                let n = if img.dim == 3 {
                    2 + u32::from(img.arrayed)
                } else {
                    n
                };
                let st = if n == 1 { u } else { self.b.ty_vector(u, n) };
                let size = if h.uav || img.ms || img.dim == 5 {
                    self.e(op::IMAGE_QUERY_SIZE, st, &[image])
                } else {
                    let mip = if self.is_undef(a[1]) {
                        self.cu(0)
                    } else {
                        self.id(a[1])?
                    };
                    self.e(op::IMAGE_QUERY_SIZE_LOD, st, &[image, mip])
                };
                let mut f = Vec::new();
                for k in 0..3 {
                    f.push(if k < n {
                        if n == 1 {
                            size
                        } else {
                            self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(size), A::Lit(k)])
                        }
                    } else {
                        undef
                    });
                }
                let last = if img.ms {
                    self.e(op::IMAGE_QUERY_SAMPLES, u, &[image])
                } else if h.uav || img.dim == 5 {
                    undef
                } else {
                    self.e(op::IMAGE_QUERY_LEVELS, u, &[image])
                };
                f.push(last);
                f
            }
        };
        self.vals.insert(v, Val::Agg(fields));
        Ok(())
    }

    fn gather(&mut self, v: V, code: u32, a: &[V]) -> Result<(), String> {
        let h = self.handle(a[0])?;
        if !matches!(Self::img(&h)?.dim, 1 | 3) {
            return Err("a gather from an image that is not 2D or a cube".into());
        }
        let (image, it, img, num) = self.image(&h)?;
        let s = self.sampler(a[1])?;
        let sit = self.b.ty_sampled_image(it);
        let si = self.e(op::SAMPLED_IMAGE, sit, &[image, s]);
        self.nonuniform(&h, si);
        let f = self.f32t();
        let coord = self.vector(f, &a[2..6], img.coords)?;
        let st = self.num_ty(num);
        let rt = self.b.ty_vector(st, 4);
        let mut args = vec![A::Id(si), A::Id(coord)];
        if code == 74 {
            args.push(A::Id(self.id(a[9])?));
        } else {
            let ch = self.int(a[8]).unwrap_or(0) as u32;
            let c = self.cu(ch);
            args.push(A::Id(c));
        }
        let mut mask = 0;
        let mut ops = Vec::new();
        let offs = [a[6], a[7], a[7]];
        self.offsets(&offs, img.offsets.min(2), &mut mask, &mut ops)?;
        if mask != 0 {
            args.push(A::Lit(mask));
            args.extend(ops);
        }
        let r = self.ea(
            if code == 74 {
                op::IMAGE_DREF_GATHER
            } else {
                op::IMAGE_GATHER
            },
            rt,
            args,
        );
        self.nonuniform(&h, r);
        self.vals.insert(v, Val::Vector(r, num));
        Ok(())
    }

    fn lod(&mut self, v: V, a: &[V]) -> Result<(), String> {
        self.b.capability(cap::IMAGE_QUERY);
        let h = self.handle(a[0])?;
        let (image, it, img, _) = self.image(&h)?;
        let s = self.sampler(a[1])?;
        let sit = self.b.ty_sampled_image(it);
        let si = self.e(op::SAMPLED_IMAGE, sit, &[image, s]);
        let f = self.f32t();
        let n = img.coords - u32::from(img.arrayed);
        let coord = self.vector(f, &a[2..5], n)?;
        let v2 = self.b.ty_vector(f, 2);
        let l = self.e(op::IMAGE_QUERY_LOD, v2, &[si, coord]);
        let clamped = self.int(a[5]).is_none_or(|x| x != 0);
        let r = self.ea(
            op::COMPOSITE_EXTRACT,
            f,
            vec![A::Id(l), A::Lit(u32::from(!clamped))],
        );
        self.set(v, r)
    }

    fn resource_atomic(&mut self, v: V, code: u32, a: &[V], ret: Ty) -> Result<(), String> {
        let h = self.handle(a[0])?;
        let ty = self.ty(ret)?;
        let wide = self.bits(ret) == 64;
        if wide {
            self.b.capability(cap::INT64_ATOMICS);
        }
        let (ptr, scope) = if matches!(h.kind, 11 | 12) {
            let c0 = if code == 78 { a[2] } else { a[1] };
            let c1 = if code == 78 { a[3] } else { a[2] };
            let dw = self.dword_of(&h, c0, c1)?;
            (self.word_ptr(&h, dw), scope::DEVICE)
        } else {
            let (p, _, img, num) = self.image_ptr(&h, true)?;
            let u = self.u32t();
            let first = if code == 78 { 2 } else { 1 };
            let coord = self.vector(u, &a[first..first + 3], img.coords)?;
            let zero = self.cu(0);
            let st = self.num_ty(num);
            let pt = self.b.ty_pointer(storage::IMAGE, st);
            let tp = self.e(op::IMAGE_TEXEL_POINTER, pt, &[p, coord, zero]);
            self.nonuniform(&h, tp);
            (tp, scope::DEVICE)
        };
        let sc = self.cu(scope);
        let se = self.cu(sem::NONE);
        let r = if code == 78 {
            let opc = match self.int(a[1]).unwrap_or(0) {
                0 => op::ATOMIC_I_ADD,
                1 => op::ATOMIC_AND,
                2 => op::ATOMIC_OR,
                3 => op::ATOMIC_XOR,
                4 => op::ATOMIC_S_MIN,
                5 => op::ATOMIC_S_MAX,
                6 => op::ATOMIC_U_MIN,
                7 => op::ATOMIC_U_MAX,
                _ => op::ATOMIC_EXCHANGE,
            };
            let x = self.id(a[5])?;
            self.e(opc, ty, &[ptr, sc, se, x])
        } else {
            let (cmp, new) = (self.id(a[4])?, self.id(a[5])?);
            self.e(
                op::ATOMIC_COMPARE_EXCHANGE,
                ty,
                &[ptr, sc, se, se, new, cmp],
            )
        };
        self.set(v, r)
    }

    fn barrier(&mut self, flags: u32) {
        let sync = flags & 1 != 0;
        let global = flags & 2 != 0;
        let group_uav = flags & 4 != 0;
        let lds = flags & 8 != 0;
        let mut semantics = 0;
        if global || group_uav {
            semantics |= sem::UNIFORM_MEMORY | sem::IMAGE_MEMORY;
        }
        if lds {
            semantics |= sem::WORKGROUP_MEMORY;
        }
        if semantics != 0 {
            semantics |= sem::ACQUIRE_RELEASE;
        }
        let mem_scope = if global {
            scope::DEVICE
        } else {
            scope::WORKGROUP
        };
        let (ms, se) = (self.cu(mem_scope), self.cu(semantics));
        if sync {
            let es = self.cu(scope::WORKGROUP);
            self.ev(op::CONTROL_BARRIER, vec![A::Id(es), A::Id(ms), A::Id(se)]);
        } else if semantics != 0 {
            self.ev(op::MEMORY_BARRIER, vec![A::Id(ms), A::Id(se)]);
        }
    }

    /// `discard`: the lanes for which `c` holds go on as helpers (demoted), in a branch of its
    /// own.
    fn discard(&mut self, c: V) -> Result<(), String> {
        self.b.capability(cap::DEMOTE_TO_HELPER_INVOCATION);
        if self.int(c) == Some(0) {
            return Ok(());
        }
        if self.int(c).is_some() {
            self.ev(op::DEMOTE_TO_HELPER_INVOCATION, vec![]);
            return Ok(());
        }
        let c = self.id(c)?;
        let demote = self.f.block(&mut self.b);
        let after = self.f.block(&mut self.b);
        self.f.blocks[self.cur].term = cfg::Term::CondBr(c, demote, after);
        self.f.blocks[self.cur].merge = Some(cfg::Merge::Selection(after));
        self.f.blocks[demote]
            .body
            .push(Ins::new(op::DEMOTE_TO_HELPER_INVOCATION, 0, 0, vec![]));
        self.f.blocks[demote].term = cfg::Term::Br(after);
        self.cur = after;
        Ok(())
    }

    // ---- built-ins and signatures ----

    fn builtin_var(&mut self, bi: u32, class: u32, ty: u32) -> u32 {
        let key = bi * 4 + u32::from(class == storage::OUTPUT);
        if let Some(&v) = self.builtins.get(&key) {
            return v;
        }
        let p = self.b.ty_pointer(class, ty);
        let var = self.b.variable(p, class, None);
        self.b.decorate(var, deco::BUILT_IN, &[bi]);
        self.interface.push(var);
        self.builtins.insert(key, var);
        var
    }

    fn load_builtin(&mut self, bi: u32, num: Num) -> Result<u32, String> {
        let t = self.num_ty(num);
        // (decorated once, as the variable is made: a built-in loaded twice is one variable)
        let new = !self.builtins.contains_key(&(bi * 4));
        let var = self.builtin_var(bi, storage::INPUT, t);
        if new && matches!(self.io.stage, Stage::Pixel) && num != Num::F32 {
            self.b.decorate(var, deco::FLAT, &[]);
        }
        Ok(self.e(op::LOAD, t, &[var]))
    }

    fn thread_id(&mut self, code: u32, a: &[V]) -> Result<u32, String> {
        let u = self.u32t();
        if code == 96 {
            return self.load_builtin(builtin::LOCAL_INVOCATION_INDEX, Num::U32);
        }
        let bi = [
            builtin::GLOBAL_INVOCATION_ID,
            builtin::WORKGROUP_ID,
            builtin::LOCAL_INVOCATION_ID,
        ][(code - 93) as usize];
        let v3 = self.b.ty_vector(u, 3);
        let var = self.builtin_var(bi, storage::INPUT, v3);
        let all = self.e(op::LOAD, v3, &[var]);
        let k = self.int(a[0]).unwrap_or(0) as u32;
        Ok(self.ea(op::COMPOSITE_EXTRACT, u, vec![A::Id(all), A::Lit(k)]))
    }

    fn elem_num(e: &SigElement) -> Num {
        match e.comp {
            4 => Num::I32,
            1 | 5 => Num::U32,
            _ => Num::F32,
        }
    }

    /// The variable of input element `k`.
    fn input(&mut self, k: usize) -> Result<Io, String> {
        if let Some(&io) = self.inputs.get(&k) {
            return Ok(io);
        }
        let e = self
            .io
            .inputs
            .get(k)
            .ok_or_else(|| format!("input element {k} is not declared"))?
            .clone();
        let stage = self.io.stage;
        // (a per-vertex attribute is an ordinary one: no system value is read so)
        let per_vertex =
            matches!(stage, Stage::Pixel) && e.kind == 0 && self.per_vertex.contains(&k);
        let array = matches!(stage, Stage::Geometry(_)) || per_vertex;
        let num = Self::elem_num(&e);
        let mut how = IoHow::Plain;
        let (scalar, cols, bi) = match (stage, e.kind) {
            (Stage::Vertex, 1) | (Stage::Vertex, 2) => {
                self.b.capability(cap::DRAW_PARAMETERS);
                let base = if e.kind == 1 {
                    builtin::BASE_VERTEX
                } else {
                    builtin::BASE_INSTANCE
                };
                let it = self.u32t();
                let base = self.builtin_var(base, storage::INPUT, it);
                how = IoHow::LessBase(base);
                (
                    Num::U32,
                    1,
                    Some(if e.kind == 1 {
                        builtin::VERTEX_INDEX
                    } else {
                        builtin::INSTANCE_INDEX
                    }),
                )
            }
            (Stage::Pixel, 3) => {
                how = IoHow::FragCoord;
                (Num::F32, 4, Some(builtin::FRAG_COORD))
            }
            (_, 3) => (Num::F32, 4, Some(builtin::POSITION)),
            (Stage::Pixel, 13) => {
                how = IoHow::Bool;
                (Num::U32, 1, Some(builtin::FRONT_FACING))
            }
            (_, 12) => {
                self.b.capability(cap::SAMPLE_RATE_SHADING);
                (Num::U32, 1, Some(builtin::SAMPLE_ID))
            }
            (_, 10) => {
                self.b.capability(cap::GEOMETRY);
                (Num::U32, 1, Some(builtin::PRIMITIVE_ID))
            }
            (_, 14) => {
                how = IoHow::Mask;
                (Num::U32, 1, Some(builtin::SAMPLE_MASK))
            }
            (_, 4) => {
                self.b.capability(cap::GEOMETRY);
                (Num::U32, 1, Some(builtin::LAYER))
            }
            (_, 5) => {
                self.b.capability(cap::GEOMETRY);
                (Num::U32, 1, Some(builtin::VIEWPORT_INDEX))
            }
            (_, 6) | (_, 7) => {
                how = IoHow::Distances;
                (
                    Num::F32,
                    1,
                    Some(if e.kind == 6 {
                        builtin::CLIP_DISTANCE
                    } else {
                        builtin::CULL_DISTANCE
                    }),
                )
            }
            (_, 28) => {
                self.b.capability(cap::FRAGMENT_BARYCENTRIC_KHR);
                self.b.extension("SPV_KHR_fragment_shader_barycentric");
                let np = matches!(e.interp, 4 | 5 | 7);
                (
                    Num::F32,
                    3,
                    Some(if np {
                        builtin::BARY_COORD_NO_PERSP_KHR
                    } else {
                        builtin::BARY_COORD_KHR
                    }),
                )
            }
            (_, 0) => (num, u32::from(e.cols).max(1), None),
            (_, kind) => return Err(format!("input of system value {kind} ({})", e.name)),
        };
        let st = self.num_ty(scalar);
        let (var, first) = if how == IoHow::Distances {
            let n = self.distances(self.io.inputs, e.kind);
            self.b.capability(if e.kind == 6 {
                cap::CLIP_DISTANCE
            } else {
                cap::CULL_DISTANCE
            });
            let arr = self.b.ty_array(st, n);
            let arr = if array { self.b.ty_array(arr, 3) } else { arr };
            let p = self.b.ty_pointer(storage::INPUT, arr);
            let var = self.b.variable(p, storage::INPUT, None);
            self.b.decorate(var, deco::BUILT_IN, &[bi.unwrap()]);
            self.interface.push(var);
            (var, first_of(self.io.inputs, k, e.kind))
        } else if how == IoHow::Mask {
            let arr = self.b.ty_array(st, 1);
            let p = self.b.ty_pointer(storage::INPUT, arr);
            let var = self.b.variable(p, storage::INPUT, None);
            self.b
                .decorate(var, deco::BUILT_IN, &[builtin::SAMPLE_MASK]);
            self.interface.push(var);
            (var, 0)
        } else {
            let t = if how == IoHow::Bool {
                self.boolt()
            } else if cols == 1 {
                st
            } else {
                self.b.ty_vector(st, cols)
            };
            let t = if array { self.b.ty_array(t, 3) } else { t };
            match bi {
                Some(bi) if !array => (self.builtin_var(bi, storage::INPUT, t), 0),
                _ => {
                    let p = self.b.ty_pointer(storage::INPUT, t);
                    let var = self.b.variable(p, storage::INPUT, None);
                    match bi {
                        Some(bi) => self.b.decorate(var, deco::BUILT_IN, &[bi]),
                        None => {
                            let row = e
                                .row
                                .ok_or_else(|| format!("input {} has no row", e.name))?;
                            self.b.decorate(var, deco::LOCATION, &[row]);
                            if e.col != 0 {
                                self.b.decorate(var, deco::COMPONENT, &[u32::from(e.col)]);
                            }
                            self.b.name(var, &format!("{}{}", e.name, e.index));
                        }
                    }
                    self.interface.push(var);
                    (var, 0)
                }
            }
        };
        if per_vertex {
            // HLSL asks `nointerpolation` of such an attribute; Vulkan takes no
            // interpolation decoration with this one.
            self.b.capability(cap::FRAGMENT_BARYCENTRIC_KHR);
            self.b.extension("SPV_KHR_fragment_shader_barycentric");
            self.b.decorate(var, deco::PER_VERTEX_KHR, &[]);
        } else if matches!(stage, Stage::Pixel) && bi.is_none() {
            let flat = num != Num::F32 || e.interp == 1;
            if flat {
                self.b.decorate(var, deco::FLAT, &[]);
            } else {
                if matches!(e.interp, 3 | 5) {
                    self.b.decorate(var, deco::CENTROID, &[]);
                }
                if matches!(e.interp, 6 | 7) {
                    self.b.capability(cap::SAMPLE_RATE_SHADING);
                    self.b.decorate(var, deco::SAMPLE, &[]);
                }
                if matches!(e.interp, 4 | 5 | 7) {
                    self.b.decorate(var, deco::NO_PERSPECTIVE, &[]);
                }
            }
        } else if matches!(stage, Stage::Pixel) && matches!(e.kind, 4 | 5 | 10 | 12) {
            self.b.decorate(var, deco::FLAT, &[]);
        }
        let io = Io {
            var,
            scalar: st,
            num: scalar,
            cols,
            how,
            array,
            first,
        };
        self.inputs.insert(k, io);
        Ok(io)
    }

    /// Elements of the clip (6) or cull (7) distance array: all such elements' columns.
    fn distances(&self, sig: &[SigElement], kind: u8) -> u32 {
        let n: u32 = sig
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| u32::from(e.cols).max(1))
            .sum();
        n.max(1)
    }

    fn load_input(&mut self, code: u32, a: &[V], ret: Ty) -> Result<u32, String> {
        let k = self
            .int(a[0])
            .ok_or("an input element that is no constant")? as usize;
        let col = self.int(a[2]).unwrap_or(0) as u32;
        let io = self.input(k)?;
        let want = self.ty(ret)?;
        let want_float = self.is_float(ret);
        let u = self.u32t();
        let mut chain = Vec::new();
        if io.array {
            // A geometry input's vertex, or the vertex of `attributeAtVertex`; vertex 0, the
            // provoking one, for a plain read of a per-vertex pixel input (it is flat).
            // shortcut: Vulkan's per-vertex order is taken as D3D's (both number from the
            // provoking vertex on the hosts measured by others; not measured here).
            let at = a.get(3).copied().filter(|&x| {
                !self.is_undef(x) && (code == 137 || matches!(self.io.stage, Stage::Geometry(_)))
            });
            chain.push(match at {
                None => self.cu(0),
                Some(x) => match self.int(x) {
                    Some(n) => self.cu(n as u32),
                    None => {
                        let x = self.id(x)?;
                        let xt = self.ty(self.m.type_of(at.unwrap()))?;
                        if xt == u {
                            x
                        } else {
                            self.e(op::U_CONVERT, u, &[x])
                        }
                    }
                },
            });
        }
        let x = match io.how {
            IoHow::Distances => {
                let at = self.cu(io.first + col);
                chain.push(at);
                let p = self.b.ty_pointer(storage::INPUT, io.scalar);
                let mut ids = vec![io.var];
                ids.extend(chain);
                let ptr = self.e(op::ACCESS_CHAIN, p, &ids);
                self.e(op::LOAD, io.scalar, &[ptr])
            }
            IoHow::Mask => {
                let zero = self.cu(0);
                let p = self.b.ty_pointer(storage::INPUT, io.scalar);
                let ptr = self.e(op::ACCESS_CHAIN, p, &[io.var, zero]);
                self.e(op::LOAD, io.scalar, &[ptr])
            }
            IoHow::Bool => {
                let bt = self.boolt();
                let b = self.e(op::LOAD, bt, &[io.var]);
                let (all, none) = (self.cu(u32::MAX), self.cu(0));
                let r = self.e(op::SELECT, u, &[b, all, none]);
                return Ok(if want == bt {
                    b
                } else if want_float {
                    let f = self.f32t();
                    self.e(op::BITCAST, f, &[r])
                } else {
                    r
                });
            }
            _ => {
                if io.cols > 1 {
                    let at = self.cu(col);
                    chain.push(at);
                }
                let x = if chain.is_empty() {
                    self.e(op::LOAD, io.scalar, &[io.var])
                } else {
                    let p = self.b.ty_pointer(storage::INPUT, io.scalar);
                    let mut ids = vec![io.var];
                    ids.extend(chain);
                    let ptr = self.e(op::ACCESS_CHAIN, p, &ids);
                    self.e(op::LOAD, io.scalar, &[ptr])
                };
                match io.how {
                    IoHow::FragCoord if col == 3 => {
                        let one = self.cf(1.0);
                        self.e(op::F_DIV, io.scalar, &[one, x])
                    }
                    IoHow::LessBase(base) => {
                        let bv = self.e(op::LOAD, u, &[base]);
                        self.e(op::I_SUB, u, &[x, bv])
                    }
                    _ => x,
                }
            }
        };
        Ok(self.fit(x, io.num, want, want_float))
    }

    /// The variable of output element `k` (of the primitive signature for `prim`).
    fn output(&mut self, k: usize, prim: bool) -> Result<Io, String> {
        let map = if prim { &self.prims } else { &self.outputs };
        if let Some(&io) = map.get(&k) {
            return Ok(io);
        }
        let sig = if prim { self.io.prims } else { self.io.outputs };
        let e = sig
            .get(k)
            .ok_or_else(|| format!("output element {k} is not declared"))?
            .clone();
        let stage = self.io.stage;
        let count = match stage {
            Stage::Mesh(m) => Some(if prim {
                m.max_primitives
            } else {
                m.max_vertices
            }),
            _ => None,
        };
        let num = Self::elem_num(&e);
        let mut how = IoHow::Plain;
        let (scalar, cols, bi) = match (stage, e.kind) {
            (Stage::Pixel, 16) => (num, u32::from(e.cols).max(1), None),
            (Stage::Pixel, 17..=19) => {
                self.depth_written = true;
                let mode = match e.kind {
                    18 => exec::MODE_DEPTH_GREATER,
                    19 => exec::MODE_DEPTH_LESS,
                    _ => 0,
                };
                if mode != 0 {
                    self.vars.insert(format!("depth mode {mode}"), 0);
                }
                (Num::F32, 1, Some(builtin::FRAG_DEPTH))
            }
            (Stage::Pixel, 20) => {
                self.stencil_written = true;
                self.b.capability(cap::STENCIL_EXPORT_EXT);
                self.b.extension("SPV_EXT_shader_stencil_export");
                (Num::U32, 1, Some(builtin::FRAG_STENCIL_REF_EXT))
            }
            (Stage::Pixel, 14) => {
                how = IoHow::Mask;
                (Num::U32, 1, Some(builtin::SAMPLE_MASK))
            }
            (_, 3) => (Num::F32, 4, Some(builtin::POSITION)),
            // (a geometry program's take the capability of its stage, a mesh program's its
            // own; a vertex program's need only the output's, not the geometry feature)
            (_, 4) => {
                match stage {
                    Stage::Geometry(_) => self.b.capability(cap::GEOMETRY),
                    Stage::Mesh(_) => {}
                    _ => self.b.capability(cap::SHADER_LAYER),
                }
                (Num::U32, 1, Some(builtin::LAYER))
            }
            (_, 5) => {
                match stage {
                    Stage::Geometry(_) => self.b.capability(cap::GEOMETRY),
                    Stage::Mesh(_) => {}
                    _ => self.b.capability(cap::SHADER_VIEWPORT_INDEX),
                }
                (Num::U32, 1, Some(builtin::VIEWPORT_INDEX))
            }
            (_, 10) => {
                if matches!(stage, Stage::Geometry(_)) {
                    self.b.capability(cap::GEOMETRY);
                }
                (Num::U32, 1, Some(builtin::PRIMITIVE_ID))
            }
            (_, 6) | (_, 7) => {
                how = IoHow::Distances;
                (
                    Num::F32,
                    1,
                    Some(if e.kind == 6 {
                        builtin::CLIP_DISTANCE
                    } else {
                        builtin::CULL_DISTANCE
                    }),
                )
            }
            (_, 30) => {
                how = IoHow::Bool;
                (Num::U32, 1, Some(builtin::CULL_PRIMITIVE_EXT))
            }
            (_, 0) => (num, u32::from(e.cols).max(1), None),
            (_, kind) => return Err(format!("output of system value {kind} ({})", e.name)),
        };
        let st = self.num_ty(scalar);
        let mut first = 0;
        let elem = match how {
            IoHow::Distances => {
                self.b.capability(if e.kind == 6 {
                    cap::CLIP_DISTANCE
                } else {
                    cap::CULL_DISTANCE
                });
                let n = self.distances(sig, e.kind);
                first = first_of(sig, k, e.kind);
                self.b.ty_array(st, n)
            }
            IoHow::Mask => self.b.ty_array(st, 1),
            IoHow::Bool => self.boolt(),
            _ if cols == 1 => st,
            _ => self.b.ty_vector(st, cols),
        };
        let t = match count {
            Some(n) => self.b.ty_array(elem, n),
            None => elem,
        };
        let p = self.b.ty_pointer(storage::OUTPUT, t);
        let var = self.b.variable(p, storage::OUTPUT, None);
        match bi {
            Some(bi) => self.b.decorate(var, deco::BUILT_IN, &[bi]),
            None => {
                let loc = if matches!(stage, Stage::Pixel) {
                    e.index
                } else {
                    let row = e
                        .row
                        .ok_or_else(|| format!("output {} has no row", e.name))?;
                    if prim { PRIM_LOCATION_BASE + row } else { row }
                };
                self.b.decorate(var, deco::LOCATION, &[loc]);
                if e.col != 0 && !matches!(stage, Stage::Pixel) {
                    self.b.decorate(var, deco::COMPONENT, &[u32::from(e.col)]);
                }
                if num != Num::F32 && !matches!(stage, Stage::Pixel) {
                    // integers are never interpolated (and a pixel stage's input says so too)
                    self.b.decorate(var, deco::FLAT, &[]);
                }
                self.b.name(var, &format!("{}{}", e.name, e.index));
            }
        }
        if prim {
            self.b.decorate(var, deco::PER_PRIMITIVE_EXT, &[]);
        }
        self.interface.push(var);
        let io = Io {
            var,
            scalar: st,
            num: scalar,
            cols,
            how,
            array: count.is_some(),
            first,
        };
        if prim {
            self.prims.insert(k, io);
        } else {
            self.outputs.insert(k, io);
        }
        Ok(io)
    }

    fn store_output(&mut self, code: u32, a: &[V]) -> Result<(), String> {
        let k = self
            .int(a[0])
            .ok_or("an output element that is no constant")? as usize;
        let col = self.int(a[2]).unwrap_or(0) as u32;
        let io = self.output(k, code == 172)?;
        let x = self.id(a[3])?;
        let from = self.m.type_of(a[3]);
        let mut chain = Vec::new();
        if io.array {
            chain.push(self.id(a[4])?);
        }
        let (target_ty, value) = match io.how {
            IoHow::Bool => {
                let bt = self.boolt();
                let v = if self.is_bool(from) {
                    x
                } else {
                    let ux = if self.is_float(from) {
                        let u = self.u32t();
                        self.e(op::BITCAST, u, &[x])
                    } else {
                        x
                    };
                    let zero = self.cu(0);
                    self.e(op::I_NOT_EQUAL, bt, &[ux, zero])
                };
                (bt, v)
            }
            _ => {
                match io.how {
                    IoHow::Distances => chain.push(self.cu(io.first + col)),
                    IoHow::Mask => chain.push(self.cu(0)),
                    _ if io.cols > 1 => chain.push(self.cu(col)),
                    _ => {}
                }
                let mt = self.ty(from)?;
                let v = if mt == io.scalar {
                    x
                } else if self.is_bool(from) {
                    let (one, zero) = (self.cu(u32::MAX), self.cu(0));
                    let u = self.u32t();
                    let r = self.e(op::SELECT, u, &[x, one, zero]);
                    if io.scalar == u {
                        r
                    } else {
                        self.e(op::BITCAST, io.scalar, &[r])
                    }
                } else {
                    self.e(op::BITCAST, io.scalar, &[x])
                };
                (io.scalar, v)
            }
        };
        let ptr = if chain.is_empty() {
            io.var
        } else {
            let p = self.b.ty_pointer(storage::OUTPUT, target_ty);
            let mut ids = vec![io.var];
            ids.extend(chain);
            self.e(op::ACCESS_CHAIN, p, &ids)
        };
        self.ev(op::STORE, vec![A::Id(ptr), A::Id(value)]);
        Ok(())
    }

    fn emit_indices(&mut self, a: &[V]) -> Result<(), String> {
        let Stage::Mesh(mesh) = self.io.stage else {
            return Err("emitIndices outside a mesh shader".into());
        };
        let u = self.u32t();
        let lines = mesh.topology == 1;
        let n = if lines { 2 } else { 3 };
        let vt = self.b.ty_vector(u, n);
        let var = match self.mesh_indices {
            Some(v) => v,
            None => {
                let arr = self.b.ty_array(vt, mesh.max_primitives);
                let p = self.b.ty_pointer(storage::OUTPUT, arr);
                let var = self.b.variable(p, storage::OUTPUT, None);
                let bi = if lines {
                    builtin::PRIMITIVE_LINE_INDICES_EXT
                } else {
                    builtin::PRIMITIVE_TRIANGLE_INDICES_EXT
                };
                self.b.decorate(var, deco::BUILT_IN, &[bi]);
                self.interface.push(var);
                self.mesh_indices = Some(var);
                var
            }
        };
        let prim = self.id(a[0])?;
        let mut ids = Vec::new();
        for &x in &a[1..=n as usize] {
            ids.push(self.id(x)?);
        }
        let idx = self.e(op::COMPOSITE_CONSTRUCT, vt, &ids);
        let p = self.b.ty_pointer(storage::OUTPUT, vt);
        let ptr = self.e(op::ACCESS_CHAIN, p, &[var, prim]);
        self.ev(op::STORE, vec![A::Id(ptr), A::Id(idx)]);
        Ok(())
    }

    // ---- waves ----

    fn wave(&mut self, v: V, code: u32, a: &[V], ret: Ty) -> Result<(), String> {
        self.b.capability(cap::GROUP_NON_UNIFORM);
        let sg = self.cu(scope::SUBGROUP);
        let bt = self.boolt();
        let u = self.u32t();
        let r = match code {
            110 => self.e(op::GROUP_NON_UNIFORM_ELECT, bt, &[sg]),
            111 => self.load_builtin(builtin::SUBGROUP_LOCAL_INVOCATION_ID, Num::U32)?,
            112 => self.load_builtin(builtin::SUBGROUP_SIZE, Num::U32)?,
            113 | 114 => {
                self.b.capability(cap::GROUP_NON_UNIFORM_VOTE);
                let x = self.id(a[0])?;
                self.e(
                    if code == 113 {
                        op::GROUP_NON_UNIFORM_ANY
                    } else {
                        op::GROUP_NON_UNIFORM_ALL
                    },
                    bt,
                    &[sg, x],
                )
            }
            115 => {
                self.b.capability(cap::GROUP_NON_UNIFORM_VOTE);
                let x = self.id(a[0])?;
                self.e(op::GROUP_NON_UNIFORM_ALL_EQUAL, bt, &[sg, x])
            }
            116 => {
                self.b.capability(cap::GROUP_NON_UNIFORM_BALLOT);
                let x = self.id(a[0])?;
                let u4 = self.b.ty_vector(u, 4);
                let b = self.e(op::GROUP_NON_UNIFORM_BALLOT, u4, &[sg, x]);
                self.vals.insert(v, Val::Vector(b, Num::U32));
                return Ok(());
            }
            117 => {
                let t = self.ty(ret)?;
                let x = self.id(a[0])?;
                let lane = self.id(a[1])?;
                if self.int(a[1]).is_some() {
                    self.b.capability(cap::GROUP_NON_UNIFORM_BALLOT);
                    self.e(op::GROUP_NON_UNIFORM_BROADCAST, t, &[sg, x, lane])
                } else {
                    self.b.capability(cap::GROUP_NON_UNIFORM_SHUFFLE);
                    self.e(op::GROUP_NON_UNIFORM_SHUFFLE, t, &[sg, x, lane])
                }
            }
            118 => {
                self.b.capability(cap::GROUP_NON_UNIFORM_BALLOT);
                let t = self.ty(ret)?;
                let x = self.id(a[0])?;
                self.e(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, t, &[sg, x])
            }
            119 | 121 => {
                self.b.capability(cap::GROUP_NON_UNIFORM_ARITHMETIC);
                let t = self.ty(ret)?;
                let x = self.id(a[0])?;
                let kind = self.int(a[1]).unwrap_or(0);
                let unsigned = self.int(a[2]).unwrap_or(0) != 0;
                let float = self.is_float(ret);
                let opc = match (kind, float, unsigned) {
                    (0, true, _) => op::GROUP_NON_UNIFORM_F_ADD,
                    (0, false, _) => op::GROUP_NON_UNIFORM_I_ADD,
                    (1, true, _) => op::GROUP_NON_UNIFORM_F_MUL,
                    (1, false, _) => op::GROUP_NON_UNIFORM_I_MUL,
                    (2, true, _) => op::GROUP_NON_UNIFORM_F_MIN,
                    (2, false, true) => op::GROUP_NON_UNIFORM_U_MIN,
                    (2, false, false) => op::GROUP_NON_UNIFORM_S_MIN,
                    (3, true, _) => op::GROUP_NON_UNIFORM_F_MAX,
                    (3, false, true) => op::GROUP_NON_UNIFORM_U_MAX,
                    (_, false, false) => op::GROUP_NON_UNIFORM_S_MAX,
                    _ => return Err(format!("wave operation {kind}")),
                };
                // reduce, or the exclusive scan of a prefix
                let group = if code == 119 { 0 } else { 2 };
                self.ea(opc, t, vec![A::Id(sg), A::Lit(group), A::Id(x)])
            }
            120 => {
                self.b.capability(cap::GROUP_NON_UNIFORM_ARITHMETIC);
                let t = self.ty(ret)?;
                let x = self.id(a[0])?;
                let opc = [
                    op::GROUP_NON_UNIFORM_BITWISE_AND,
                    op::GROUP_NON_UNIFORM_BITWISE_OR,
                    op::GROUP_NON_UNIFORM_BITWISE_XOR,
                ][self.int(a[1]).unwrap_or(0).clamp(0, 2) as usize];
                self.ea(opc, t, vec![A::Id(sg), A::Lit(0), A::Id(x)])
            }
            122 => {
                let t = self.ty(ret)?;
                let x = self.id(a[0])?;
                if self.int(a[1]).is_some() {
                    self.b.capability(cap::GROUP_NON_UNIFORM_QUAD);
                    let lane = self.id(a[1])?;
                    self.e(op::GROUP_NON_UNIFORM_QUAD_BROADCAST, t, &[sg, x, lane])
                } else {
                    // a lane chosen per lane: a shuffle within the quad
                    self.b.capability(cap::GROUP_NON_UNIFORM_SHUFFLE);
                    let own = self.load_builtin(builtin::SUBGROUP_LOCAL_INVOCATION_ID, Num::U32)?;
                    let (not3, k3) = (self.cu(!3), self.cu(3));
                    let base = self.e(op::BITWISE_AND, u, &[own, not3]);
                    let l = self.id(a[1])?;
                    let l = self.e(op::BITWISE_AND, u, &[l, k3]);
                    let lane = self.e(op::BITWISE_OR, u, &[base, l]);
                    self.e(op::GROUP_NON_UNIFORM_SHUFFLE, t, &[sg, x, lane])
                }
            }
            123 => {
                self.b.capability(cap::GROUP_NON_UNIFORM_QUAD);
                let t = self.ty(ret)?;
                let x = self.id(a[0])?;
                let dir = self.cu(self.int(a[1]).unwrap_or(0) as u32);
                self.e(op::GROUP_NON_UNIFORM_QUAD_SWAP, t, &[sg, x, dir])
            }
            135 | 136 => {
                self.b.capability(cap::GROUP_NON_UNIFORM_BALLOT);
                let x = self.id(a[0])?;
                let u4 = self.b.ty_vector(u, 4);
                let b = self.e(op::GROUP_NON_UNIFORM_BALLOT, u4, &[sg, x]);
                let group = if code == 135 { 0 } else { 2 };
                self.ea(
                    op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    u,
                    vec![A::Id(sg), A::Lit(group), A::Id(b)],
                )
            }
            _ => return Err(format!("wave dx.op {code} has no SPIR-V form yet")),
        };
        self.set(v, r)
    }

    // ---- ray queries ----

    fn ray_query(&mut self, v: V, code: u32, a: &[V], ret: Ty) -> Result<(), String> {
        self.b.capability(cap::RAY_QUERY_KHR);
        self.b.extension("SPV_KHR_ray_query");
        let rq = self.b.ty_ray_query();
        if code == 178 {
            let p = self.b.ty_pointer(storage::FUNCTION, rq);
            let var = self.b.id();
            self.locals.push(Ins::new(
                op::VARIABLE,
                p,
                var,
                vec![A::Lit(storage::FUNCTION)],
            ));
            let flags = self.int(a[0]).unwrap_or(0) as u32;
            self.vars.insert(format!("rq flags {var}"), flags);
            self.vals.insert(v, Val::RayQuery(var));
            return Ok(());
        }
        let Val::RayQuery(q) = self.val(a[0])? else {
            return Err("a ray query that is no allocation".into());
        };
        let u = self.u32t();
        let f = self.f32t();
        let bt = self.boolt();
        let v3 = self.b.ty_vector(f, 3);
        let committed = |code: u32| -> u32 {
            u32::from(matches!(
                code,
                184 | 188 | 189 | 192 | 194 | 200 | 207..=212 | 215
            ))
        };
        let which = self.cu(committed(code));
        let r = match code {
            179 => {
                let h = self.handle(a[1])?;
                let at = self.b.ty_acceleration_structure();
                let var = self.descriptor_var(&h, "rtas", at, storage::UNIFORM_CONSTANT, false);
                let p = self.descriptor_ptr(
                    &h,
                    var,
                    storage::UNIFORM_CONSTANT,
                    at,
                    cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                );
                let accel = self.e(op::LOAD, at, &[p]);
                let fixed = *self.vars.get(&format!("rq flags {q}")).unwrap_or(&0);
                let flags = self.id(a[2])?;
                let flags = if fixed != 0 {
                    let k = self.cu(fixed);
                    self.e(op::BITWISE_OR, u, &[flags, k])
                } else {
                    flags
                };
                let mask = self.id(a[3])?;
                let origin = self.vector(f, &a[4..7], 3)?;
                let tmin = self.id(a[7])?;
                let dir = self.vector(f, &a[8..11], 3)?;
                let tmax = self.id(a[11])?;
                self.ev(
                    op::RAY_QUERY_INITIALIZE,
                    [q, accel, flags, mask, origin, tmin, dir, tmax]
                        .iter()
                        .map(|&x| A::Id(x))
                        .collect(),
                );
                return Ok(());
            }
            180 => self.e(op::RAY_QUERY_PROCEED, bt, &[q]),
            181 => {
                self.ev(op::RAY_QUERY_TERMINATE, vec![A::Id(q)]);
                return Ok(());
            }
            182 => {
                self.ev(op::RAY_QUERY_CONFIRM_INTERSECTION, vec![A::Id(q)]);
                return Ok(());
            }
            183 => {
                let t = self.id(a[1])?;
                self.ev(
                    op::RAY_QUERY_GENERATE_INTERSECTION,
                    vec![A::Id(q), A::Id(t)],
                );
                return Ok(());
            }
            184 | 185 => self.e(op::RAY_QUERY_GET_INTERSECTION_TYPE, u, &[q, which]),
            186..=189 => {
                let m43 = self.b.ty_matrix(v3, 4);
                let opc = if matches!(code, 186 | 188) {
                    6031
                } else {
                    6032
                };
                let mtx = self.e(opc, m43, &[q, which]);
                let (row, col) = (
                    self.int(a[1]).unwrap_or(0) as u32,
                    self.int(a[2]).unwrap_or(0) as u32,
                );
                self.ea(
                    op::COMPOSITE_EXTRACT,
                    f,
                    vec![A::Id(mtx), A::Lit(col), A::Lit(row)],
                )
            }
            190 => {
                let o = self.e(6026, bt, &[q]);
                self.e(op::LOGICAL_NOT, bt, &[o])
            }
            191 | 192 => self.e(6025, bt, &[q, which]),
            193 | 194 => {
                let v2 = self.b.ty_vector(f, 2);
                let bc = self.e(6024, v2, &[q, which]);
                let k = self.int(a[1]).unwrap_or(0) as u32;
                self.ea(op::COMPOSITE_EXTRACT, f, vec![A::Id(bc), A::Lit(k)])
            }
            195 => self.e(6017, u, &[q]),
            196 | 197 => {
                let w = self.e(if code == 196 { 6030 } else { 6029 }, v3, &[q]);
                let k = self.int(a[1]).unwrap_or(0) as u32;
                self.ea(op::COMPOSITE_EXTRACT, f, vec![A::Id(w), A::Lit(k)])
            }
            198 => self.e(6016, f, &[q]),
            199 | 200 => self.e(6018, f, &[q, which]),
            201 | 207 => self.e(6020, u, &[q, which]),
            202 | 208 => self.e(6019, u, &[q, which]),
            203 | 209 => self.e(6022, u, &[q, which]),
            204 | 210 => self.e(6023, u, &[q, which]),
            205 | 206 | 211 | 212 => {
                let opc = if matches!(code, 205 | 211) {
                    6028
                } else {
                    6027
                };
                let w = self.e(opc, v3, &[q, which]);
                let k = self.int(a[1]).unwrap_or(0) as u32;
                self.ea(op::COMPOSITE_EXTRACT, f, vec![A::Id(w), A::Lit(k)])
            }
            // The instance's contribution to the hit group index: its record offset in the binding table.
            214 | 215 => self.e(6021, u, &[q, which]),
            _ => return Err(format!("ray query dx.op {code} has no SPIR-V form yet")),
        };
        let _ = ret;
        self.set(v, r)
    }

    // ---- the entry point ----

    /// Rasterizer-ordered views: the whole program runs in the pixel's interlock, from the top
    /// of the entry to one return.
    fn interlock(&mut self) {
        self.b.capability(cap::FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT);
        self.b.extension("SPV_EXT_fragment_shader_interlock");
        let exit = self.f.block(&mut self.b);
        for blk in &mut self.f.blocks {
            if blk.term == cfg::Term::Ret {
                blk.term = cfg::Term::Br(exit);
            }
        }
        self.f.blocks[exit]
            .body
            .push(Ins::new(op::END_INVOCATION_INTERLOCK, 0, 0, vec![]));
        self.f.blocks[exit].term = cfg::Term::Ret;
        self.f.blocks[0]
            .body
            .insert(0, Ins::new(op::BEGIN_INVOCATION_INTERLOCK, 0, 0, vec![]));
    }

    fn entry(&mut self, main: u32) -> Result<(), String> {
        let interface = std::mem::take(&mut self.interface);
        let model = match self.io.stage {
            Stage::Vertex => exec::VERTEX,
            Stage::Pixel => exec::FRAGMENT,
            Stage::Compute => exec::GL_COMPUTE,
            Stage::Mesh(_) => {
                self.b.capability(cap::MESH_SHADING_EXT);
                self.b.extension("SPV_EXT_mesh_shader");
                exec::MESH_EXT
            }
            Stage::Geometry(_) => {
                self.b.capability(cap::GEOMETRY);
                exec::GEOMETRY
            }
        };
        self.b.entry_point(model, main, "main", &interface);
        // As the console's code and NVIDIA's D3D12 compiler had it: a wave's lanes together again
        // where their branches and loops end, before the next lane-crossing operation; and NaNs,
        // infinities and signed zeros kept, so the code's guards against them stay.
        let modes = crate::emit::host_spirv_modes();
        if modes & crate::emit::MODE_RECONVERGE != 0 {
            self.b.extension("SPV_KHR_maximal_reconvergence");
            self.b.execution_mode(main, exec::MODE_MAXIMALLY_RECONVERGES_KHR, &[]);
        }
        if modes & crate::emit::MODE_NAN_PRESERVE32 != 0 {
            self.b.capability(cap::SIGNED_ZERO_INF_NAN_PRESERVE);
            self.b.execution_mode(main, exec::MODE_SIGNED_ZERO_INF_NAN_PRESERVE, &[32]);
        }
        if let Some(n) = self.io.wave_size {
            self.b.processed(&format!("larp.wave_size={n}"));
        }
        match self.io.stage {
            Stage::Pixel => {
                self.b
                    .execution_mode(main, exec::MODE_ORIGIN_UPPER_LEFT, &[]);
                if self.io.early_depth {
                    self.b
                        .execution_mode(main, exec::MODE_EARLY_FRAGMENT_TESTS, &[]);
                }
                if self.depth_written {
                    self.b.execution_mode(main, exec::MODE_DEPTH_REPLACING, &[]);
                    for m in [exec::MODE_DEPTH_GREATER, exec::MODE_DEPTH_LESS] {
                        if self.vars.contains_key(&format!("depth mode {m}")) {
                            self.b.execution_mode(main, m, &[]);
                        }
                    }
                }
                if self.stencil_written {
                    self.b
                        .execution_mode(main, exec::MODE_STENCIL_REF_REPLACING_EXT, &[]);
                }
                if self.rov {
                    self.b
                        .execution_mode(main, exec::MODE_PIXEL_INTERLOCK_ORDERED_EXT, &[]);
                }
            }
            Stage::Compute => {
                let t = self
                    .io
                    .threads
                    .ok_or("a compute program without a thread group")?;
                self.b.execution_mode(main, exec::MODE_LOCAL_SIZE, &t);
            }
            Stage::Mesh(mesh) => {
                let t = self
                    .io
                    .threads
                    .ok_or("a mesh program without a thread group")?;
                self.b.execution_mode(main, exec::MODE_LOCAL_SIZE, &t);
                self.b
                    .execution_mode(main, exec::MODE_OUTPUT_VERTICES, &[mesh.max_vertices]);
                self.b.execution_mode(
                    main,
                    exec::MODE_OUTPUT_PRIMITIVES_EXT,
                    &[mesh.max_primitives],
                );
                let topo = if mesh.topology == 1 {
                    exec::MODE_OUTPUT_LINES_EXT
                } else {
                    exec::MODE_OUTPUT_TRIANGLES_EXT
                };
                self.b.execution_mode(main, topo, &[]);
            }
            Stage::Geometry(g) => {
                self.b.execution_mode(main, exec::MODE_TRIANGLES, &[]);
                self.b
                    .execution_mode(main, exec::MODE_OUTPUT_TRIANGLE_STRIP, &[]);
                self.b
                    .execution_mode(main, exec::MODE_OUTPUT_VERTICES, &[g.max_vertices]);
                self.b.execution_mode(main, exec::MODE_INVOCATIONS, &[1]);
            }
            Stage::Vertex => {}
        }
        Ok(())
    }
}

/// The storage class of an LLVM address space.
fn space_class(space: u32) -> u32 {
    match space {
        3 => storage::WORKGROUP,
        _ => storage::PRIVATE,
    }
}

/// The first component of element `k` in its stage's clip (6) or cull (7) distance array.
fn first_of(sig: &[SigElement], k: usize, kind: u8) -> u32 {
    sig[..k]
        .iter()
        .filter(|e| e.kind == kind)
        .map(|e| u32::from(e.cols).max(1))
        .sum()
}

#[cfg(test)]
mod tests {
    use crate::emit::bitcode::{Attr, Bin, Cast, Rmw, Term, V, pred};
    use crate::emit::container::SigElement;
    use crate::emit::shader::Shader;
    use crate::emit::{rect, spirv};

    fn element(name: &str, kind: u8, comp: u8, interp: u8, row: u32, cols: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp,
            row: Some(row),
            col: 0,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        }
    }

    /// Checks `words` with `spirv-val` (nothing where the tool is missing) and
    /// writes them to `LARP_SPIRV_DUMP/<name>.spv` if that is set.
    fn check(name: &str, words: &[u32]) {
        if let Ok(dir) = std::env::var("LARP_SPIRV_DUMP") {
            std::fs::write(format!("{dir}/{name}.spv"), spirv::bytes(words)).unwrap();
        }
        if let Some(Err(e)) = spirv::validate(words) {
            panic!("{name}: {e}");
        }
    }

    /// A program that writes zeros to every output, as `host::stub` builds it.
    fn stub(pixel: bool, outputs: Vec<SigElement>) -> Vec<u32> {
        use crate::emit::bitcode::{Attr, Term};
        let mut s = crate::emit::shader::Shader::new(pixel);
        let b = s.entry;
        for (id, e) in outputs.iter().enumerate() {
            for col in 0..e.cols {
                let (suffix, zero) = if e.comp == 9 {
                    (".f32", s.m.f32(0))
                } else {
                    (".i32", s.m.i32(0))
                };
                let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), zero];
                s.op(
                    b,
                    &format!("storeOutput{suffix}"),
                    Attr::NoUnwind,
                    s.t.void,
                    5,
                    &args,
                );
            }
        }
        s.outputs = outputs;
        s.m.terminate(b, Term::Ret);
        s.finish_spirv().unwrap()
    }

    #[test]
    fn the_stub_stages_write_valid_spirv() {
        check(
            "stub_ps",
            &stub(true, vec![element("SV_Target", 16, 9, 0, 0, 4)]),
        );
        let vs = vec![
            element("TEXCOORD", 0, 9, 2, 0, 4),
            element("FLAT", 0, 5, 1, 1, 2),
            element("SV_ClipDistance", 6, 9, 2, 2, 2),
            element("SV_Position", 3, 9, 4, 3, 4),
        ];
        check("stub_vs", &stub(false, vs));
    }

    #[test]
    fn the_quad_mask_pixel_shader_writes_valid_spirv() {
        use crate::emit::bitcode::{Attr, Term};
        let mut s = crate::emit::shader::Shader::new(true);
        s.inputs = vec![element("SV_Position", 3, 9, 4, 0, 4)];
        s.inputs[0].usage = 0;
        let b = s.entry;
        let h = s.user_data_handle();
        s.user_data = 1;
        let row = s.m.i32(0);
        let r = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[h, row],
        );
        let mask = s.m.extract(b, r, 0);
        s.kill_by_quad_mask(b, 0, mask);
        s.m.terminate(b, Term::Ret);
        check("quad_mask_ps", &s.finish_spirv().unwrap());
    }

    #[test]
    fn the_rectangle_list_geometry_shader_writes_valid_spirv() {
        let outputs = vec![
            element("SV_Position", 3, 9, 4, 0, 4),
            element("TEXCOORD", 0, 9, 2, 1, 2),
            element("COLOR", 0, 5, 1, 2, 1),
        ];
        let mut ps_inputs = outputs.clone();
        ps_inputs.push(element("SV_PrimitiveID", 10, 5, 1, 3, 1));
        check(
            "rect_gs",
            &rect::rect_list_gs_spirv(outputs.clone(), &ps_inputs).unwrap(),
        );
        check(
            "rect_gs_alone",
            &rect::rect_list_gs_spirv(outputs, &[]).unwrap(),
        );
    }

    /// `dx.op.loadInput` of column `col` of input `id`.
    fn input(s: &mut Shader, b: usize, id: u32, col: u8, float: bool) -> V {
        let (name, ty) = if float {
            ("loadInput.f32", s.t.f32)
        } else {
            ("loadInput.i32", s.t.i32)
        };
        let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
        s.op(b, name, Attr::ReadNone, ty, 4, &args)
    }

    fn output(s: &mut Shader, b: usize, id: u32, col: u8, v: V) {
        let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), v];
        let name = if s.m.type_of(v) == s.t.f32 {
            "storeOutput.f32"
        } else {
            "storeOutput.i32"
        };
        s.op(b, name, Attr::NoUnwind, s.t.void, 5, &args);
    }

    fn f(s: &mut Shader, x: f32) -> V {
        s.m.f32(x.to_bits())
    }

    /// A pixel program that samples a heap texture through a heap sampler in a loop, takes
    /// derivatives, adds to a raw UAV through a non-uniform heap index and writes a target.
    #[test]
    fn a_sampling_pixel_program_writes_valid_spirv() {
        let mut s = Shader::new(true);
        s.inputs = vec![
            element("TEXCOORD", 0, 9, 2, 0, 2),
            element("INDEX", 0, 5, 1, 1, 1),
        ];
        s.outputs = vec![element("SV_Target", 16, 9, 0, 0, 4)];
        let (entry, head, body, exit) =
            (s.entry, s.m.new_block(), s.m.new_block(), s.m.new_block());
        let u = input(&mut s, entry, 0, 0, true);
        let v = input(&mut s, entry, 0, 1, true);
        let index = input(&mut s, entry, 1, 0, false);
        let tex = s.heap_handle(entry, index, false, true, (2, 0x409));
        let three = s.m.i32(3);
        let smp = s.heap_handle(entry, three, true, false, (14, 0));
        let (fu, iu) = (s.m.undef(s.t.f32), s.m.undef(s.t.i32));
        let args = [tex, smp, u, v, fu, fu, iu, iu, iu, fu];
        let r0 = s.op(entry, "sample.f32", Attr::ReadOnly, s.t.res_ret, 60, &args);
        let x0 = s.m.extract(entry, r0, 0);
        s.m.terminate(entry, Term::Br(head));
        // for (i = 0; i < 4; i++) acc += sampleLevel(tex, uv, i).y
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let i = s.m.phi(head, i32t);
        let acc = s.m.phi(head, f32t);
        let four = s.m.i32(4);
        let more = s.m.cmp(head, pred::SLT, i, four);
        s.m.terminate(head, Term::CondBr(more, body, exit));
        let lod = s.m.cast(body, Cast::SiToFp, i, f32t);
        let args = [tex, smp, u, v, fu, fu, iu, iu, iu, lod];
        let r = s.op(
            body,
            "sampleLevel.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            62,
            &args,
        );
        let y = s.m.extract(body, r, 1);
        let acc2 = s.m.bin(body, Bin::Add, acc, y);
        let one = s.m.i32(1);
        let i2 = s.m.bin(body, Bin::Add, i, one);
        s.m.terminate(body, Term::Br(head));
        let zero = s.m.i32(0);
        s.m.set_phi(i, vec![(zero, entry), (i2, body)]);
        s.m.set_phi(acc, vec![(x0, entry), (acc2, body)]);
        let dx = s.op(exit, "unary.f32", Attr::ReadNone, f32t, 83, &[u]);
        let dy = s.op(exit, "unary.f32", Attr::ReadNone, f32t, 86, &[v]);
        let uav = s.heap_handle(exit, index, false, true, (11 | 0x1000, 0));
        let at = s.m.i32(16);
        let args = [uav, zero, at, iu, iu, one];
        let _ = s.op(exit, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
        let gargs = [tex, smp, u, v, fu, fu, iu, iu, one];
        let g = s.op(
            exit,
            "textureGather.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            73,
            &gargs,
        );
        let gw = s.m.extract(exit, g, 3);
        output(&mut s, exit, 0, 0, acc);
        output(&mut s, exit, 0, 1, dx);
        output(&mut s, exit, 0, 2, dy);
        output(&mut s, exit, 0, 3, gw);
        s.m.terminate(exit, Term::Ret);
        check("sampling_ps", &s.finish_spirv().unwrap());
    }

    /// A compute program of group memory, barriers, wave operations, group-memory and
    /// buffer atomics, typed stores and dimensions.
    #[test]
    fn a_group_memory_compute_program_writes_valid_spirv() {
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.lds_dwords = 64;
        let b = s.entry;
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let zero = s.m.i32(0);
        let tid = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[zero]);
        let lds = s.lds();
        let p = s.m.element(b, lds, tid);
        s.m.store(b, p, tid);
        let mode = s.m.i32(9);
        s.op(b, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);
        let one = s.m.i32(1);
        let mask = s.m.i32(63);
        let next = s.m.bin(b, Bin::Add, tid, one);
        let next = s.m.bin(b, Bin::And, next, mask);
        let q = s.m.element(b, lds, next);
        let x = s.m.load(b, q);
        let _ = s.m.atomic(b, Rmw::UMax, q, tid);
        let _ = s.m.cmpxchg(b, p, x, tid);
        let (k0, k1) = (s.m.i8(0), s.m.i8(1));
        let sum = s.op(
            b,
            "waveActiveOp.i32",
            Attr::NoUnwind,
            i32t,
            119,
            &[x, k0, k1],
        );
        let lane = s.op(
            b,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            i32t,
            117,
            &[sum, one],
        );
        let first = s.op(
            b,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[lane],
        );
        let h = s.user_data_handle();
        s.user_data = 1;
        let r = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[h, zero],
        );
        let slot = s.m.extract(b, r, 0);
        let img = s.heap_handle(b, slot, false, false, (2 | 0x1000, 0x409));
        let fx = s.m.cast(b, Cast::UiToFp, first, f32t);
        let iu = s.m.undef(i32t);
        let m = s.m.i8(15);
        let args = [img, tid, zero, iu, fx, fx, fx, fx, m];
        s.op(b, "textureStore.f32", Attr::NoUnwind, s.t.void, 67, &args);
        let dims = s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let d = s.op(b, "getDimensions", Attr::ReadOnly, dims, 72, &[img, iu]);
        let w = s.m.extract(b, d, 0);
        let typed = s.heap_handle(b, slot, false, false, (10 | 0x1000, 0x405));
        let args = [typed, tid, iu, w, w, w, w, m];
        s.op(b, "bufferStore.i32", Attr::NoUnwind, s.t.void, 69, &args);
        let raw = s.root_uav_handle(2);
        let two = s.m.i32(2);
        let byte = s.m.bin(b, Bin::Shl, tid, two);
        let args = [raw, byte, iu, sum, iu, iu, iu, s.m.i8(1), s.m.i32(4)];
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &args,
        );
        let srv = s.root_srv_handle(3);
        let args = [srv, byte, iu, s.m.i8(1), s.m.i32(4)];
        let l = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &args,
        );
        let lf = s.m.extract(b, l, 0);
        let lb = s.m.cast(b, Cast::Bitcast, lf, i32t);
        let args = [raw, s.m.i32(0), byte, iu, iu, lb];
        let _ = s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
        s.m.terminate(b, Term::Ret);
        // translated for 32-lane waves: the host reads it from a note (`larp_vk::reflect`)
        s.wave_size = Some(32);
        let words = s.finish_spirv().unwrap();
        check("group_memory_cs", &words);
        let bytes = spirv::bytes(&words);
        assert!(bytes.windows(18).any(|w| w == b"larp.wave_size=32\0"), "no wave size note");
    }

    /// The device's execution modes (lanes regrouped, NaNs kept) and a division by a number
    /// that may be 0, guarded as D3D has it.
    #[test]
    fn the_host_modes_and_a_guarded_division_write_valid_spirv() {
        use crate::emit::bitcode::{Attr, Term};
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        let b = s.entry;
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let tid = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, i32t, 95, &[zero]);
        let seven = s.m.i32(7);
        let q = s.m.bin(b, Bin::UDiv, seven, tid);
        let r = s.m.bin(b, Bin::URem, q, tid);
        let raw = s.root_uav_handle(2);
        let two = s.m.i32(2);
        let byte = s.m.bin(b, Bin::Shl, tid, two);
        let iu = s.m.undef(i32t);
        let args = [raw, byte, iu, r, iu, iu, iu, s.m.i8(1), s.m.i32(4)];
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &args);
        s.m.terminate(b, Term::Ret);
        crate::emit::set_host_spirv_modes(crate::emit::MODE_RECONVERGE | crate::emit::MODE_NAN_PRESERVE32);
        let words = s.finish_spirv();
        crate::emit::set_host_spirv_modes(0);
        let words = words.unwrap();
        check("host_modes_cs", &words);
        // OpExecutionMode (16, 3 or 4 words) with MaximallyReconvergesKHR, SignedZeroInfNanPreserve 32
        let modes: Vec<u32> = words.windows(3).filter(|w| w[0] & 0xffff == 16).map(|w| w[2]).collect();
        assert!(modes.contains(&6023) && modes.contains(&4461), "modes {modes:?}");
        let selects = words.iter().filter(|&&w| w == (4 << 16 | 169) || w == (6 << 16 | 169)).count();
        assert!(selects >= 4, "the divisions are not guarded");
    }

    /// A vertex program reading attributes and its vertex and instance numbers.
    #[test]
    fn a_vertex_program_with_system_values_writes_valid_spirv() {
        let mut s = Shader::new(false);
        s.inputs = vec![
            element("POSITION", 0, 9, 0, 0, 3),
            element("SV_VertexID", 1, 5, 0, 1, 1),
            element("SV_InstanceID", 2, 5, 0, 2, 1),
        ];
        s.outputs = vec![
            element("SV_Position", 3, 9, 4, 0, 4),
            element("ID", 0, 5, 1, 1, 2),
            element("SV_RenderTargetArrayIndex", 4, 5, 1, 2, 1),
        ];
        let b = s.entry;
        let x = input(&mut s, b, 0, 0, true);
        let y = input(&mut s, b, 0, 1, true);
        let z = input(&mut s, b, 0, 2, true);
        let vid = input(&mut s, b, 1, 0, false);
        let iid = input(&mut s, b, 2, 0, false);
        let one = f(&mut s, 1.0);
        output(&mut s, b, 0, 0, x);
        output(&mut s, b, 0, 1, y);
        output(&mut s, b, 0, 2, z);
        output(&mut s, b, 0, 3, one);
        output(&mut s, b, 1, 0, vid);
        output(&mut s, b, 1, 1, iid);
        output(&mut s, b, 2, 0, iid);
        s.m.terminate(b, Term::Ret);
        check("system_values_vs", &s.finish_spirv().unwrap());
    }

    /// A pixel program reading its position and facing and writing depth, stencil and an
    /// integer target.
    #[test]
    fn a_depth_writing_pixel_program_writes_valid_spirv() {
        let mut s = Shader::new(true);
        let mut position = element("SV_Position", 3, 9, 4, 0, 4);
        position.usage = 0b1100;
        s.inputs = vec![
            position,
            element("SV_IsFrontFace", 13, 1, 1, 1, 1),
            element("SV_SampleIndex", 12, 5, 1, 2, 1),
        ];
        s.outputs = vec![
            element("SV_Target", 16, 5, 0, 0, 2),
            element("SV_Depth", 17, 9, 0, u32::MAX, 1),
            element("SV_StencilRef", 20, 5, 0, u32::MAX, 1),
        ];
        s.outputs[1].row = None;
        s.outputs[2].row = None;
        let b = s.entry;
        let z = input(&mut s, b, 0, 2, true);
        let w = input(&mut s, b, 0, 3, true);
        let front = input(&mut s, b, 1, 0, false);
        let sample = input(&mut s, b, 2, 0, false);
        let depth = s.m.bin(b, Bin::Mul, z, w);
        output(&mut s, b, 0, 0, front);
        output(&mut s, b, 0, 1, sample);
        output(&mut s, b, 1, 0, depth);
        output(&mut s, b, 2, 0, sample);
        s.m.terminate(b, Term::Ret);
        check("depth_ps", &s.finish_spirv().unwrap());
    }

    /// A pixel program reading an attribute at each vertex of its triangle and plainly.
    #[test]
    fn attributes_at_vertices_write_valid_spirv() {
        let mut s = Shader::new(true);
        s.inputs = vec![
            element("COLOR", 0, 9, 1, 0, 2),
            element("SV_Barycentrics", 28, 9, 2, 1, 3),
        ];
        s.outputs = vec![element("SV_Target", 16, 9, 0, 0, 4)];
        let b = s.entry;
        let f32t = s.t.f32;
        let mut sum = input(&mut s, b, 0, 1, true);
        for vertex in 0..3u8 {
            let w = input(&mut s, b, 1, vertex, true);
            let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), s.m.i8(vertex)];
            let x = s.op(b, "attributeAtVertex.f32", Attr::ReadNone, f32t, 137, &args);
            let x = s.m.bin(b, Bin::Mul, x, w);
            sum = s.m.bin(b, Bin::Add, sum, x);
        }
        for col in 0..4 {
            output(&mut s, b, 0, col, sum);
        }
        s.m.terminate(b, Term::Ret);
        check("per_vertex_ps", &s.finish_spirv().unwrap());
    }

    /// A pixel program of the remaining operation families: ballots, wave bit and prefix
    /// operations, quad operations, bit counts, bit fields, doubles, levels of detail,
    /// comparison, bias and gradient samples, helper lanes and a discard.
    #[test]
    fn the_remaining_operations_write_valid_spirv() {
        let mut s = Shader::new(true);
        s.inputs = vec![
            element("TEXCOORD", 0, 9, 2, 0, 2),
            element("INDEX", 0, 5, 1, 1, 1),
        ];
        s.outputs = vec![element("SV_Target", 16, 5, 0, 0, 4)];
        let b = s.entry;
        let (i32t, f32t, i1) = (s.t.i32, s.t.f32, s.t.i1);
        let void = s.t.void;
        let u = input(&mut s, b, 0, 0, true);
        let v = input(&mut s, b, 0, 1, true);
        let n = input(&mut s, b, 1, 0, false);
        let (zero, one, three) = (s.m.i32(0), s.m.i32(1), s.m.i32(3));
        let odd = s.m.cmp(b, pred::EQ, n, one);
        let fouri32 = s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot = s.op(b, "waveActiveBallot", Attr::NoUnwind, fouri32, 116, &[odd]);
        let bx = s.m.extract(b, ballot, 0);
        let any = s.op(b, "waveAnyTrue", Attr::NoUnwind, i1, 113, &[odd]);
        let all = s.op(b, "waveAllTrue", Attr::NoUnwind, i1, 114, &[odd]);
        let both = s.m.bin(b, Bin::And, any, all);
        let (k0, k1, k2) = (s.m.i8(0), s.m.i8(1), s.m.i8(2));
        let bit = s.op(b, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[n, k1]);
        let pre = s.op(
            b,
            "wavePrefixOp.i32",
            Attr::NoUnwind,
            i32t,
            121,
            &[bit, k0, k1],
        );
        let lane = s.op(b, "waveGetLaneIndex", Attr::ReadNone, i32t, 111, &[]);
        let ql = s.op(
            b,
            "quadReadLaneAt.i32",
            Attr::NoUnwind,
            i32t,
            122,
            &[pre, three],
        );
        let qx = s.op(b, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[ql, k2]);
        let count = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[qx]);
        let low = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[count]);
        let high = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 33, &[low]);
        let shigh = s.op(b, "unaryBits.i32", Attr::ReadNone, i32t, 34, &[high]);
        let five = s.m.i32(5);
        let field = s.op(
            b,
            "tertiary.i32",
            Attr::ReadNone,
            i32t,
            51,
            &[five, three, shigh],
        );
        let ufield = s.op(
            b,
            "tertiary.i32",
            Attr::ReadNone,
            i32t,
            52,
            &[five, three, field],
        );
        let ins = s.op(
            b,
            "quaternary.i32",
            Attr::ReadNone,
            i32t,
            53,
            &[five, three, ufield, lane],
        );
        let mad = s.op(
            b,
            "tertiary.i32",
            Attr::ReadNone,
            i32t,
            48,
            &[ins, three, bx],
        );
        let f64t = s.m.double();
        let d = s.op(b, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[mad, n]);
        let split = s.m.named_struct("dx.types.splitdouble", vec![i32t; 2]);
        let parts = s.op(b, "splitDouble.f64", Attr::ReadNone, split, 102, &[d]);
        let hi = s.m.extract(b, parts, 1);
        let tex = s.heap_handle(b, zero, false, false, (2, 0x409));
        let smp = s.heap_handle(b, one, true, false, (14, 0));
        let cmp = s.heap_handle(b, three, true, false, (14 | 0x8000, 0));
        let fu = s.m.undef(f32t);
        let iu = s.m.undef(i32t);
        let t = s.m.bool(true);
        let lod = s.op(
            b,
            "calculateLOD.f32",
            Attr::ReadOnly,
            f32t,
            81,
            &[tex, smp, u, v, fu, t],
        );
        let args = [tex, cmp, u, v, fu, fu, iu, iu, iu, lod, fu];
        let c0 = s.op(b, "sampleCmp.f32", Attr::ReadOnly, s.t.res_ret, 64, &args);
        let args = [tex, cmp, u, v, fu, fu, iu, iu, iu, lod];
        let c1 = s.op(
            b,
            "sampleCmpLevelZero.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            65,
            &args,
        );
        let two = s.m.i32(2);
        let args = [tex, smp, u, v, fu, fu, one, two, iu, lod, fu];
        let s0 = s.op(b, "sampleBias.f32", Attr::ReadOnly, s.t.res_ret, 61, &args);
        let args = [tex, smp, u, v, fu, fu, iu, iu, iu, u, v, fu, v, u, fu, fu];
        let s1 = s.op(b, "sampleGrad.f32", Attr::ReadOnly, s.t.res_ret, 63, &args);
        let mut acc = s.m.extract(b, c0, 0);
        for r in [c1, s0, s1] {
            let x = s.m.extract(b, r, 0);
            acc = s.m.bin(b, Bin::Add, acc, x);
        }
        let helper = s.op(b, "isHelperLane.i1", Attr::ReadOnly, i1, 221, &[]);
        let gone = s.m.bin(b, Bin::Or, helper, both);
        s.op(b, "discard", Attr::NoUnwind, void, 82, &[gone]);
        let ai = s.m.cast(b, Cast::Bitcast, acc, i32t);
        output(&mut s, b, 0, 0, hi);
        output(&mut s, b, 0, 1, ai);
        output(&mut s, b, 0, 2, mad);
        output(&mut s, b, 0, 3, lane);
        s.m.terminate(b, Term::Ret);
        check("remaining_ps", &s.finish_spirv().unwrap());
    }

    /// A mesh program writing one triangle's vertices, indices and a per-primitive value.
    #[test]
    fn a_mesh_program_writes_valid_spirv() {
        use crate::emit::shader::Mesh;
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.mesh = Some(Mesh {
            max_vertices: 3,
            max_primitives: 1,
            topology: 2,
        });
        s.outputs = vec![
            element("SV_Position", 3, 9, 4, 0, 4),
            element("COLOR", 0, 9, 2, 1, 1),
        ];
        s.prims = vec![
            element("LAYER", 0, 5, 1, 0, 1),
            element("SV_RenderTargetArrayIndex", 4, 5, 1, 1, 1),
        ];
        let (entry, write, done) = (s.entry, s.m.new_block(), s.m.new_block());
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let tid = s.op(
            entry,
            "threadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            95,
            &[zero],
        );
        let (three, one) = (s.m.i32(3), s.m.i32(1));
        s.op(
            entry,
            "setMeshOutputCounts",
            Attr::NoUnwind,
            s.t.void,
            168,
            &[three, one],
        );
        let some = s.m.cmp(entry, pred::IULT, tid, three);
        s.m.terminate(entry, Term::CondBr(some, write, done));
        let fx = s.m.cast(write, Cast::UiToFp, tid, s.t.f32);
        let fone = f(&mut s, 1.0);
        let iu = s.m.undef(i32t);
        let _ = iu;
        for (id, col, v) in [
            (0u32, 0u8, fx),
            (0, 1, fx),
            (0, 2, fx),
            (0, 3, fone),
            (1, 0, fx),
        ] {
            let args = [s.m.i32(id), s.m.i32(0), s.m.i8(col), v, tid];
            s.op(
                write,
                "storeVertexOutput.f32",
                Attr::NoUnwind,
                s.t.void,
                171,
                &args,
            );
        }
        let is_first = s.m.cmp(write, pred::EQ, tid, zero);
        let (indices, after) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(write, Term::CondBr(is_first, indices, after));
        let two = s.m.i32(2);
        s.op(
            indices,
            "emitIndices",
            Attr::NoUnwind,
            s.t.void,
            169,
            &[zero, zero, one, two],
        );
        let args = [s.m.i32(0), s.m.i32(0), s.m.i8(0), two, zero];
        s.op(
            indices,
            "storePrimitiveOutput.i32",
            Attr::NoUnwind,
            s.t.void,
            172,
            &args,
        );
        let args = [s.m.i32(1), s.m.i32(0), s.m.i8(0), one, zero];
        s.op(
            indices,
            "storePrimitiveOutput.i32",
            Attr::NoUnwind,
            s.t.void,
            172,
            &args,
        );
        s.m.terminate(indices, Term::Br(after));
        s.m.terminate(after, Term::Br(done));
        s.m.terminate(done, Term::Ret);
        check("mesh_ms", &s.finish_spirv().unwrap());
    }

    /// Every DXBC container in the file `LARP_BOOK` names (a local shader book, as for
    /// `levers::the_book_validates_with_the_levers`) translated for Vulkan and checked by
    /// `spirv-val`: counts per outcome, and the commonest reasons a program has no valid
    /// SPIR-V. `LARP_SPIRV_DUMP` keeps each invalid module as `<offset>.spv`.
    #[test]
    #[ignore = "needs LARP_BOOK and spirv-val"]
    fn the_book_writes_valid_spirv() {
        use std::collections::{HashMap, HashSet};
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let path = std::env::var_os("LARP_BOOK").expect("LARP_BOOK");
        let data = std::fs::read(path).expect("the book");
        let mut seen = HashSet::new();
        let containers: Vec<(usize, &[u8])> = (0..data.len().saturating_sub(4))
            .filter(|&at| &data[at..at + 4] == b"DXBC")
            .filter_map(|at| {
                let size = crate::Container::parse(&data[at..]).ok()?.size;
                Some((at, &data[at..at + size]))
            })
            .filter(|(_, c)| seen.insert(*c))
            .collect();
        let dump = std::env::var("LARP_SPIRV_DUMP").ok();
        let next = AtomicUsize::new(0);
        let [valid, invalid, no_form, untranslated] =
            std::array::from_fn::<_, 4, _>(|_| AtomicUsize::new(0));
        let reasons: Mutex<HashMap<String, usize>> = Mutex::new(HashMap::new());
        let note = |what: String| *reasons.lock().unwrap().entry(what).or_default() += 1;
        std::thread::scope(|s| {
            for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
                s.spawn(|| {
                    while let Some(&(at, c)) = containers.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let shader = match crate::emit::translate_spirv(c) {
                            Ok(shader) => shader,
                            Err(crate::ShaderError::Spirv(e)) => {
                                no_form.fetch_add(1, Ordering::Relaxed);
                                note(format!("no form: {e}"));
                                continue;
                            }
                            Err(_) => {
                                untranslated.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        };
                        match spirv::validate(&shader.spirv).expect("spirv-val") {
                            Ok(()) => {
                                valid.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(e) => {
                                invalid.fetch_add(1, Ordering::Relaxed);
                                // the first line, without its ids
                                let line = e.lines().next().unwrap_or("").to_owned();
                                let line: String = line.split(['\'', '%']).step_by(2).collect();
                                note(format!("invalid: {line}"));
                                if let Some(dir) = &dump {
                                    let _ = std::fs::write(
                                        format!("{dir}/{at}.spv"),
                                        spirv::bytes(&shader.spirv),
                                    );
                                }
                            }
                        }
                    }
                });
            }
        });
        let mut reasons: Vec<_> = reasons.into_inner().unwrap().into_iter().collect();
        reasons.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (what, n) in reasons.iter().take(40) {
            println!("{n:6} {what}");
        }
        println!(
            "book: {} containers, {} valid, {} invalid, {} without a SPIR-V form, {} untranslated",
            containers.len(),
            valid.into_inner(),
            invalid.into_inner(),
            no_form.into_inner(),
            untranslated.into_inner()
        );
    }
}
