//! Pipeline states, from SPIR-V programs: compute, graphics (`D3D12_GRAPHICS_PIPELINE_STATE_DESC`)
//! and pipeline-state streams (mesh pipelines). The root signature is matched to what the
//! programs bind when the pipeline is made ([`larp_vk::RootSignature::layout`]), so binding one
//! on a list costs a lookup of nothing.

#![allow(non_snake_case)]

use std::sync::Arc;

use larp_vk::vk;

use crate::com::*;
use crate::device::Device;
use crate::hand::*;
use crate::own::*;
use crate::types::*;
use larp_vk::reflect::{self, Bound};

/// A pipeline made from D3D12's description: the Vulkan pipeline and where its root arguments go.
pub struct Native {
    pub vk: larp_vk::Pipeline,
    pub layout: Arc<larp_vk::SignatureLayout>,
    /// Vertex buffer slots' strides come from the list (`IASetVertexBuffers`), as D3D12's do.
    pub compute: bool,
}

pub struct State {
    pub(crate) common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) native: Native,
}

impl HasCommon for State {
    fn common(&self) -> &Common {
        &self.common
    }

    fn named(&self, name: &str) {
        self.device.vk.name_pipeline(self.native.vk.raw, name);
    }
}

/// Never made: this crate makes no ray-tracing state objects.
pub type StateObject = crate::debug::Never;

/// A program's SPIR-V words, which the bytecode must be.
fn spirv(code: &D3D12_SHADER_BYTECODE) -> Result<Option<Vec<u32>>> {
    if code.pShaderBytecode.is_null() || code.BytecodeLength == 0 {
        return Ok(None);
    }
    // SAFETY: the caller's bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength)
    };
    reflect::words(bytes)
        .map(Some)
        .ok_or_else(|| invalid("a program that is not SPIR-V (translate it first)"))
}

/// The bindings of every program, merged (sorted by set and binding, one entry a binding; a
/// uniform block's bytes the largest any program reads).
fn merged<'a>(programs: impl IntoIterator<Item = &'a [u32]>) -> Result<Vec<Bound>> {
    let mut all = Vec::new();
    for words in programs {
        all.extend(
            reflect::bound(words).ok_or_else(|| invalid("a program's SPIR-V is malformed"))?,
        );
    }
    all.sort_unstable_by_key(|b| (b.set, b.binding, std::cmp::Reverse(b.bytes)));
    all.dedup_by_key(|b| (b.set, b.binding));
    Ok(all)
}

/// A typed DXGI format's Vulkan format (a render target's, a vertex input's).
fn typed(dxgi: DXGI_FORMAT) -> vk::Format {
    let d = dxgi.0 as u32;
    larp_vk::format::resource(d)
        .and_then(|image| larp_vk::format::view(d, image))
        .map_or(vk::Format::UNDEFINED, |v| v.format)
}

/// A graphics pipeline's state, read from either form of description.
#[derive(Default)]
struct Graphics {
    /// The stream's root signature (a description's is the caller's to give).
    root: Option<ID3D12RootSignature>,
    vs: Option<Vec<u32>>,
    ps: Option<Vec<u32>>,
    gs: Option<Vec<u32>>,
    ms: Option<Vec<u32>>,
    tess: bool,
    amplification: bool,
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    raster: larp_vk::Rasterizer,
    depth: larp_vk::DepthStencil,
    elements: Vec<(String, D3D12_INPUT_ELEMENT_DESC)>,
    strip_cut: bool,
    topology: u32,
    targets: D3D12_RT_FORMAT_ARRAY,
    dsv: DXGI_FORMAT,
    samples: u32,
}

fn rasterizer(r: &D3D12_RASTERIZER_DESC) -> larp_vk::Rasterizer {
    larp_vk::Rasterizer {
        fill: larp_vk::d3d12::fill(r.FillMode.0 as u32).unwrap_or(vk::PolygonMode::FILL),
        cull: larp_vk::d3d12::cull(r.CullMode.0 as u32).unwrap_or(vk::CullModeFlags::BACK),
        front_counter_clockwise: r.FrontCounterClockwise.as_bool(),
        depth_bias: r.DepthBias,
        depth_bias_clamp: r.DepthBiasClamp,
        slope_scaled_depth_bias: r.SlopeScaledDepthBias,
        depth_clip: r.DepthClipEnable.as_bool(),
        conservative: r.ConservativeRaster.0 != 0,
    }
}

fn stencil_face(f: &D3D12_DEPTH_STENCILOP_DESC) -> larp_vk::StencilFace {
    use larp_vk::d3d12::{compare, stencil_op};
    larp_vk::StencilFace {
        fail: stencil_op(f.StencilFailOp.0 as u32).unwrap_or(vk::StencilOp::KEEP),
        depth_fail: stencil_op(f.StencilDepthFailOp.0 as u32).unwrap_or(vk::StencilOp::KEEP),
        pass: stencil_op(f.StencilPassOp.0 as u32).unwrap_or(vk::StencilOp::KEEP),
        compare: compare(f.StencilFunc.0 as u32).unwrap_or(vk::CompareOp::ALWAYS),
    }
}

fn depth_stencil(d: &D3D12_DEPTH_STENCIL_DESC1) -> larp_vk::DepthStencil {
    larp_vk::DepthStencil {
        depth_test: d.DepthEnable.as_bool(),
        depth_write: d.DepthEnable.as_bool() && d.DepthWriteMask.0 != 0,
        depth_compare: larp_vk::d3d12::compare(d.DepthFunc.0 as u32).unwrap_or(vk::CompareOp::LESS),
        stencil_test: d.StencilEnable.as_bool(),
        stencil_read_mask: d.StencilReadMask,
        stencil_write_mask: d.StencilWriteMask,
        front: stencil_face(&d.FrontFace),
        back: stencil_face(&d.BackFace),
        depth_bounds: d.DepthBoundsTestEnable.as_bool(),
    }
}

fn depth_stencil1(d: &D3D12_DEPTH_STENCIL_DESC) -> D3D12_DEPTH_STENCIL_DESC1 {
    D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: d.DepthEnable,
        DepthWriteMask: d.DepthWriteMask,
        DepthFunc: d.DepthFunc,
        StencilEnable: d.StencilEnable,
        StencilReadMask: d.StencilReadMask,
        StencilWriteMask: d.StencilWriteMask,
        FrontFace: d.FrontFace,
        BackFace: d.BackFace,
        DepthBoundsTestEnable: false.into(),
    }
}

/// An input layout's elements, their names owned.
///
/// # Safety
/// The layout's elements and their names alive.
unsafe fn elements(layout: &D3D12_INPUT_LAYOUT_DESC) -> Vec<(String, D3D12_INPUT_ELEMENT_DESC)> {
    if layout.pInputElementDescs.is_null() {
        return Vec::new();
    }
    // SAFETY: the caller's.
    unsafe { std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize) }
        .iter()
        .map(|e| {
            // SAFETY: the caller's NUL-terminated name.
            let name =
                String::from_utf8_lossy(unsafe { e.SemanticName.as_bytes() }).to_ascii_uppercase();
            (name, *e)
        })
        .collect()
}

impl Graphics {
    /// From `D3D12_GRAPHICS_PIPELINE_STATE_DESC`.
    ///
    /// # Safety
    /// The description's pointers alive.
    unsafe fn from_desc(d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Result<Self> {
        Ok(Self {
            root: None,
            vs: spirv(&d.VS)?,
            ps: spirv(&d.PS)?,
            gs: spirv(&d.GS)?,
            ms: None,
            tess: !d.HS.pShaderBytecode.is_null() || !d.DS.pShaderBytecode.is_null(),
            amplification: false,
            blend: d.BlendState,
            sample_mask: d.SampleMask,
            raster: rasterizer(&d.RasterizerState),
            depth: depth_stencil(&depth_stencil1(&d.DepthStencilState)),
            // SAFETY: the caller's.
            elements: unsafe { elements(&d.InputLayout) },
            strip_cut: d.IBStripCutValue.0 != 0,
            topology: d.PrimitiveTopologyType.0 as u32,
            targets: D3D12_RT_FORMAT_ARRAY {
                RTFormats: d.RTVFormats,
                NumRenderTargets: d.NumRenderTargets,
            },
            dsv: d.DSVFormat,
            samples: d.SampleDesc.Count,
        })
    }

    /// D3D12's defaults for what a stream leaves out.
    fn stream_defaults() -> Self {
        let mut blend = D3D12_BLEND_DESC::default();
        for t in &mut blend.RenderTarget {
            t.SrcBlend = D3D12_BLEND(2);
            t.DestBlend = D3D12_BLEND(1);
            t.BlendOp = D3D12_BLEND_OP(1);
            t.SrcBlendAlpha = D3D12_BLEND(2);
            t.DestBlendAlpha = D3D12_BLEND(1);
            t.BlendOpAlpha = D3D12_BLEND_OP(1);
            t.RenderTargetWriteMask = 0xf;
        }
        Self {
            blend,
            sample_mask: u32::MAX,
            samples: 1,
            ..Default::default()
        }
    }

    fn vk_desc<'a>(
        &'a self,
        device: &larp_vk::Device,
        inputs: &'a [larp_vk::VertexInput],
        targets: &'a [vk::Format],
    ) -> larp_vk::GraphicsDesc<'a> {
        let code = |w: &'a Option<Vec<u32>>| {
            w.as_deref().map(|spirv| larp_vk::ShaderCode {
                spirv,
                wave_size: reflect::wave_size(spirv),
            })
        };
        let b = &self.blend;
        let mut blend = larp_vk::Blend {
            alpha_to_coverage: b.AlphaToCoverageEnable.as_bool(),
            independent: b.IndependentBlendEnable.as_bool(),
            logic_op: None,
            targets: Default::default(),
        };
        if b.RenderTarget[0].LogicOpEnable.as_bool() {
            blend.logic_op = larp_vk::d3d12::logic_op(b.RenderTarget[0].LogicOp.0 as u32);
        }
        use larp_vk::d3d12::{blend as factor, blend_alpha, blend_op};
        for (t, d) in blend.targets.iter_mut().zip(&b.RenderTarget) {
            *t = larp_vk::TargetBlend {
                enable: d.BlendEnable.as_bool(),
                src: factor(d.SrcBlend.0 as u32).unwrap_or(vk::BlendFactor::ONE),
                dst: factor(d.DestBlend.0 as u32).unwrap_or(vk::BlendFactor::ZERO),
                op: blend_op(d.BlendOp.0 as u32).unwrap_or(vk::BlendOp::ADD),
                src_alpha: blend_alpha(d.SrcBlendAlpha.0 as u32).unwrap_or(vk::BlendFactor::ONE),
                dst_alpha: blend_alpha(d.DestBlendAlpha.0 as u32).unwrap_or(vk::BlendFactor::ZERO),
                op_alpha: blend_op(d.BlendOpAlpha.0 as u32).unwrap_or(vk::BlendOp::ADD),
                write_mask: larp_vk::d3d12::write_mask(d.RenderTargetWriteMask),
            };
        }
        let depth_format = if self.dsv.0 == 0 {
            vk::Format::UNDEFINED
        } else {
            larp_vk::format::depth(device, self.dsv.0 as u32).unwrap_or(vk::Format::UNDEFINED)
        };
        larp_vk::GraphicsDesc {
            vertex: code(&self.vs),
            geometry: code(&self.gs),
            mesh: code(&self.ms),
            pixel: code(&self.ps),
            inputs,
            topology: larp_vk::d3d12::topology_type(self.topology)
                .unwrap_or(vk::PrimitiveTopology::TRIANGLE_LIST),
            strip_cut: self.strip_cut,
            rasterizer: self.raster,
            depth_stencil: self.depth,
            blend,
            sample_mask: self.sample_mask,
            samples: self.samples.max(1),
            targets,
            depth_format,
        }
    }

    /// The vertex inputs: each element at the `Location` of the vertex program's input of its
    /// semantic (`TEXCOORD1`; `POSITION` for index 0 too).
    fn inputs(&self) -> Vec<larp_vk::VertexInput> {
        let Some(vs) = &self.vs else {
            return Vec::new();
        };
        let located = reflect::inputs(vs);
        let mut next = [0u32; 32];
        let mut out = Vec::with_capacity(self.elements.len());
        for (name, e) in &self.elements {
            let format = typed(e.Format);
            let slot = e.InputSlot as usize % 32;
            let offset = if e.AlignedByteOffset == u32::MAX {
                next[slot]
            } else {
                e.AlignedByteOffset
            };
            let bytes =
                larp_vk::format::texel(format, vk::ImageAspectFlags::COLOR).map_or(0, |t| t.0);
            next[slot] = offset + bytes;
            let indexed = format!("{name}{}", e.SemanticIndex);
            let location = located
                .iter()
                .find(|(n, _)| *n == indexed || (e.SemanticIndex == 0 && n == name))
                .map(|&(_, l)| l);
            // An element the program does not read is left out, as D3D12 leaves it unread.
            let Some(location) = location else { continue };
            out.push(larp_vk::VertexInput {
                location,
                slot: e.InputSlot,
                format,
                offset,
                per_instance: e.InputSlotClass.0 == 1,
                step_rate: e.InstanceDataStepRate,
            });
        }
        out
    }

    fn make(self, lanes: &larp_vk::Lanes, root: &larp_vk::RootSignature) -> Result<Native> {
        if self.tess {
            return Err(invalid("hull and domain programs are not supported"));
        }
        if self.amplification {
            return Err(invalid("amplification programs are not supported"));
        }
        let programs = [&self.vs, &self.gs, &self.ms, &self.ps];
        let bound = merged(programs.iter().filter_map(|p| p.as_deref()))?;
        let layout = lanes.check(root.layout(&bound)).map_err(vk)?;
        let inputs = self.inputs();
        let n = (self.targets.NumRenderTargets as usize).min(8);
        let targets: Vec<vk::Format> = self.targets.RTFormats[..n]
            .iter()
            .map(|&f| typed(f))
            .collect();
        let device = lanes.device();
        let desc = self.vk_desc(device, &inputs, &targets);
        let vk = lanes
            .check(larp_vk::Pipeline::graphics(device, &layout.vk, &desc))
            .map_err(vk)?;
        Ok(Native {
            vk,
            layout,
            compute: false,
        })
    }
}

fn compute(
    lanes: &larp_vk::Lanes,
    root: &larp_vk::RootSignature,
    cs: Option<Vec<u32>>,
) -> Result<Native> {
    let cs = cs.ok_or_else(|| invalid("no compute program"))?;
    let bound = merged([cs.as_slice()])?;
    let layout = lanes.check(root.layout(&bound)).map_err(vk)?;
    let vk = lanes
        .check(larp_vk::Pipeline::compute(
            lanes.device(),
            &layout.vk,
            &cs,
            reflect::wave_size(&cs),
        ))
        .map_err(vk)?;
    Ok(Native {
        vk,
        layout,
        compute: true,
    })
}

/// A compute pipeline of `root` (the description's `pRootSignature` is not read).
///
/// # Safety
/// The description's program alive.
pub unsafe fn native_compute(
    lanes: &larp_vk::Lanes,
    root: &larp_vk::RootSignature,
    d: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
) -> Result<Native> {
    lanes.alive().map_err(vk)?;
    compute(lanes, root, spirv(&d.CS)?)
}

/// A graphics pipeline of `root` (the description's `pRootSignature` is not read).
///
/// # Safety
/// The description's pointers alive.
pub unsafe fn native_graphics(
    lanes: &larp_vk::Lanes,
    root: &larp_vk::RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) -> Result<Native> {
    lanes.alive().map_err(vk)?;
    // SAFETY: the caller's.
    unsafe { Graphics::from_desc(d) }?.make(lanes, root)
}

/// A pipeline of a stream, of `root` (a root signature subobject's is not read: it must be null).
///
/// # Safety
/// The stream's bytes and the pointers in them alive.
pub unsafe fn native_stream(
    lanes: &larp_vk::Lanes,
    root: &larp_vk::RootSignature,
    d: &D3D12_PIPELINE_STATE_STREAM_DESC,
) -> Result<Native> {
    lanes.alive().map_err(vk)?;
    // SAFETY: the caller's.
    let (g, cs) = unsafe { stream(d) }?;
    if g.root.is_some() {
        return Err(invalid("a stream of a native root signature names another"));
    }
    if cs.is_some() {
        compute(lanes, root, cs)
    } else {
        g.make(lanes, root)
    }
}

/// The root signature a description names.
fn root_of(root: &Option<ID3D12RootSignature>) -> Result<&larp_vk::RootSignature> {
    root.as_ref()
        .map(|r| &*r.0.native)
        .ok_or_else(|| invalid("no root signature"))
}

/// A stream subobject's description: its alignment and bytes.
fn subobject(ty: i32) -> Option<(usize, usize)> {
    use std::mem::{align_of, size_of};
    fn of<T>() -> Option<(usize, usize)> {
        Some((align_of::<T>(), size_of::<T>()))
    }
    match ty {
        0 => of::<*const ()>(),
        1..=6 | 24 | 25 => of::<D3D12_SHADER_BYTECODE>(),
        7 => of::<D3D12_STREAM_OUTPUT_DESC>(),
        8 => of::<D3D12_BLEND_DESC>(),
        9 | 13 | 14 | 16 | 18 | 20 => of::<u32>(),
        10 => of::<D3D12_RASTERIZER_DESC>(),
        11 => of::<D3D12_DEPTH_STENCIL_DESC>(),
        12 => of::<D3D12_INPUT_LAYOUT_DESC>(),
        15 => of::<D3D12_RT_FORMAT_ARRAY>(),
        17 => of::<DXGI_SAMPLE_DESC>(),
        19 => of::<D3D12_CACHED_PIPELINE_STATE>(),
        21 => of::<D3D12_DEPTH_STENCIL_DESC1>(),
        // view instancing: a count, a pointer, flags
        22 => Some((8, 24)),
        // DEPTH_STENCIL2: two faces of 20 bytes each
        26 => Some((4, 60)),
        // RASTERIZER1, RASTERIZER2
        27 => Some((4, 44)),
        28 => Some((4, 40)),
        _ => None,
    }
}

/// From a pipeline-state stream.
///
/// # Safety
/// The stream's bytes and the pointers in them alive.
unsafe fn stream(d: &D3D12_PIPELINE_STATE_STREAM_DESC) -> Result<(Graphics, Option<Vec<u32>>)> {
    let base = d.pPipelineStateSubobjectStream.cast::<u8>().cast_const();
    if base.is_null() {
        return Err(invalid("no stream"));
    }
    let mut g = Graphics::stream_defaults();
    let mut cs = None;
    let mut at = 0usize;
    while at + 4 <= d.SizeInBytes {
        // SAFETY: inside the caller's stream (each subobject is pointer-aligned there).
        let ty = unsafe { base.add(at).cast::<i32>().read_unaligned() };
        let (align, size) =
            subobject(ty).ok_or_else(|| invalid(format!("stream subobject type {ty}")))?;
        let inner = (at + 4).next_multiple_of(align);
        if inner + size > d.SizeInBytes {
            return Err(invalid("a stream subobject past the stream's end"));
        }
        // SAFETY: `size` bytes of the stream at `inner`, of the type `ty` names.
        let p = unsafe { base.add(inner) };
        unsafe {
            match ty {
                0 => {
                    let raw = p.cast::<*const ()>().read_unaligned();
                    if !raw.is_null() {
                        g.root = Some(ID3D12RootSignature::from_raw_clone(raw.cast()));
                    }
                }
                1 => g.vs = spirv(&p.cast::<D3D12_SHADER_BYTECODE>().read_unaligned())?,
                2 => g.ps = spirv(&p.cast::<D3D12_SHADER_BYTECODE>().read_unaligned())?,
                3 | 4 => {
                    g.tess |= !p
                        .cast::<D3D12_SHADER_BYTECODE>()
                        .read_unaligned()
                        .pShaderBytecode
                        .is_null()
                }
                5 => g.gs = spirv(&p.cast::<D3D12_SHADER_BYTECODE>().read_unaligned())?,
                6 => cs = spirv(&p.cast::<D3D12_SHADER_BYTECODE>().read_unaligned())?,
                24 => {
                    g.amplification |= !p
                        .cast::<D3D12_SHADER_BYTECODE>()
                        .read_unaligned()
                        .pShaderBytecode
                        .is_null()
                }
                25 => g.ms = spirv(&p.cast::<D3D12_SHADER_BYTECODE>().read_unaligned())?,
                8 => g.blend = p.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => g.sample_mask = p.cast::<u32>().read_unaligned(),
                10 => g.raster = rasterizer(&p.cast::<D3D12_RASTERIZER_DESC>().read_unaligned()),
                11 => {
                    g.depth = depth_stencil(&depth_stencil1(
                        &p.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned(),
                    ))
                }
                21 => {
                    g.depth = depth_stencil(&p.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned())
                }
                12 => g.elements = elements(&p.cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned()),
                13 => g.strip_cut = p.cast::<u32>().read_unaligned() != 0,
                14 => g.topology = p.cast::<u32>().read_unaligned(),
                15 => g.targets = p.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned(),
                16 => g.dsv = DXGI_FORMAT(p.cast::<i32>().read_unaligned()),
                17 => g.samples = p.cast::<DXGI_SAMPLE_DESC>().read_unaligned().Count,
                26..=28 => {
                    tracing::warn!(ty, "pipeline stream: subobject read as its defaults")
                }
                _ => {}
            }
        }
        at = (inner + size).next_multiple_of(std::mem::align_of::<*const ()>());
    }
    Ok((g, cs))
}

impl ID3D12Device {
    fn state(&self, native: Native) -> State {
        State {
            common: Common::default(),
            device: Arc::clone(&self.0.lent()),
            native,
        }
    }

    pub unsafe fn CreateComputePipelineState<T: Interface>(
        &self,
        pdesc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    ) -> Result<T> {
        // SAFETY: the caller's description.
        let d = unsafe { pdesc.as_ref() }.ok_or_else(|| invalid("no description"))?;
        let root = root_of(&d.pRootSignature)?;
        // SAFETY: as above.
        let native = unsafe { native_compute(&self.0.lanes, root, d) }?;
        ID3D12PipelineState(Arc::new(self.state(native)).into()).cast()
    }

    pub unsafe fn CreateGraphicsPipelineState<T: Interface>(
        &self,
        pdesc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    ) -> Result<T> {
        // SAFETY: the caller's description.
        let d = unsafe { pdesc.as_ref() }.ok_or_else(|| invalid("no description"))?;
        let root = root_of(&d.pRootSignature)?;
        // SAFETY: as above.
        let native = unsafe { native_graphics(&self.0.lanes, root, d) }?;
        ID3D12PipelineState(Arc::new(self.state(native)).into()).cast()
    }

    pub unsafe fn CreatePipelineState<T: Interface>(
        &self,
        pdesc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    ) -> Result<T> {
        self.0.alive()?;
        // SAFETY: the caller's description.
        let d = unsafe { pdesc.as_ref() }.ok_or_else(|| invalid("no description"))?;
        // SAFETY: as above.
        let (g, cs) = unsafe { stream(d) }?;
        let root = g.root.clone();
        let root = root_of(&root)?;
        let lanes = &self.0.lanes;
        let native = if cs.is_some() {
            compute(lanes, root, cs)?
        } else {
            g.make(lanes, root)?
        };
        ID3D12PipelineState(Arc::new(self.state(native)).into()).cast()
    }
}

impl ID3D12PipelineState {
    /// Not D3D12's: the Vulkan pipeline, where its root arguments go, and whether it computes.
    pub fn native(&self) -> (&larp_vk::Pipeline, &Arc<larp_vk::RootMap>, bool) {
        let n = &self.0.native;
        (&n.vk, &n.layout.map, n.compute)
    }

    /// Not D3D12's: its name (`SetName`).
    pub fn name(&self) -> String {
        self.0
            .common
            .name
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Vulkan keeps pipelines in the device's pipeline cache; the blob is empty, and a pipeline
    /// made with it is made as without.
    pub unsafe fn GetCachedBlob(&self) -> Result<ID3DBlob> {
        Ok(ID3DBlob::new(&[]))
    }

    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }
}
