//! Host checks for emitted shaders: pipeline creation on Vulkan (`larp-vk`), through the root
//! signatures and pipeline layouts `larp-gpu` makes, so a translation is checked as the layer
//! would bind it. Shaders are checked as SPIR-V: translate inside [`super::for_vulkan`].

use std::sync::Arc;

use larp_vk::reflect::{self, Bound};
use larp_vk::{
    CBV, DescriptorHeaps, Device, DeviceOptions, GraphicsDesc, Kind, Pipeline, RootDesc,
    RootParam, RootSignature, SRV, ShaderCode, UAV, VertexInput, vk,
};

use super::HostShader;
use super::container::SigElement;

/// `D3D12_SHADER_VISIBILITY`: all stages, the vertex, pixel and mesh stage.
pub const ALL: u32 = 0;
pub const VERTEX: u32 = 1;
pub const PIXEL: u32 = 5;
pub const MESH: u32 = 7;

/// The root signature flags: input assembler input, both heaps directly indexed.
const ROOT_FLAGS: u32 = 0x1 | 0x400 | 0x800;

pub struct Host {
    pub device: Arc<Device>,
    heaps: Arc<DescriptorHeaps>,
}

/// An element's format: its components' type, as many as it has.
fn format(e: &SigElement) -> vk::Format {
    let i = usize::from(e.cols.clamp(1, 4)) - 1;
    match e.comp {
        9 => [
            vk::Format::R32_SFLOAT,
            vk::Format::R32G32_SFLOAT,
            vk::Format::R32G32B32_SFLOAT,
            vk::Format::R32G32B32A32_SFLOAT,
        ][i],
        4 => [
            vk::Format::R32_SINT,
            vk::Format::R32G32_SINT,
            vk::Format::R32G32B32_SINT,
            vk::Format::R32G32B32A32_SINT,
        ][i],
        _ => [
            vk::Format::R32_UINT,
            vk::Format::R32G32_UINT,
            vk::Format::R32G32B32_UINT,
            vk::Format::R32G32B32A32_UINT,
        ][i],
    }
}

fn target_format(e: &SigElement) -> vk::Format {
    match e.comp {
        9 => vk::Format::R32G32B32A32_SFLOAT,
        4 => vk::Format::R32G32B32A32_SINT,
        _ => vk::Format::R32G32B32A32_UINT,
    }
}

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// A program's SPIR-V.
fn code(s: &HostShader) -> Result<ShaderCode<'_>, String> {
    if s.spirv.is_empty() {
        return Err("no SPIR-V (translate inside `emit::for_vulkan`)".to_owned());
    }
    Ok(ShaderCode {
        spirv: &s.spirv,
        wave_size: reflect::wave_size(&s.spirv),
    })
}

/// The bindings of every program, merged (sorted by set and binding, one entry a binding; a
/// uniform block's bytes the largest any program reads).
fn bound<'a>(programs: impl IntoIterator<Item = &'a HostShader>) -> Result<Vec<Bound>, String> {
    let mut all = Vec::new();
    for s in programs {
        all.extend(reflect::bound(&s.spirv).ok_or("a program's SPIR-V is malformed")?);
    }
    all.sort_unstable_by_key(|b| (b.set, b.binding, std::cmp::Reverse(b.bytes)));
    all.dedup_by_key(|b| (b.set, b.binding));
    Ok(all)
}

/// The targets and depth a pixel program's outputs need, and the depth test that writes them.
fn targets(ps: &HostShader) -> (Vec<vk::Format>, vk::Format, larp_vk::DepthStencil) {
    let outputs = &ps.signature.outputs;
    let mut targets = Vec::new();
    for o in outputs.iter().filter(|o| o.kind == 16) {
        let n = o.row.unwrap_or(0) as usize;
        if targets.len() <= n {
            targets.resize(n + 1, vk::Format::UNDEFINED);
        }
        targets[n] = target_format(o);
    }
    let mut depth = larp_vk::DepthStencil {
        depth_test: false,
        depth_write: false,
        ..Default::default()
    };
    let mut format = vk::Format::UNDEFINED;
    if outputs.iter().any(|o| matches!(o.kind, 17..=19)) {
        format = vk::Format::D32_SFLOAT;
        depth.depth_test = true;
        depth.depth_write = true;
        depth.depth_compare = vk::CompareOp::ALWAYS;
    }
    if outputs.iter().any(|o| o.kind == 20) {
        format = vk::Format::D32_SFLOAT_S8_UINT;
        depth.stencil_test = true;
    }
    (targets, format, depth)
}

impl Host {
    /// The default Vulkan device. A software device (lavapipe and the like) is refused unless
    /// `LARP_SOFTWARE=1`: it takes pipelines no card would.
    pub fn new() -> Result<Self, String> {
        Self::with_software(std::env::var("LARP_SOFTWARE").is_ok_and(|v| v == "1"))
    }

    /// [`Host::new`], a software device allowed or not.
    pub fn with_software(software: bool) -> Result<Self, String> {
        let device = Device::new(&DeviceOptions::default()).map_err(err)?;
        if device.props.device_type == vk::PhysicalDeviceType::CPU && !software {
            return Err(format!(
                "the default device is a software one ({}); LARP_SOFTWARE=1 checks on it all the same",
                device.name()
            ));
        }
        let samplers = 2048.min(DescriptorHeaps::most_samplers(&device));
        let heaps = Arc::new(DescriptorHeaps::new(&device, 4096, samplers).map_err(err)?);
        Ok(Host { device, heaps })
    }

    /// The root signature translated shaders expect: user data per stage
    /// at `b0`, immediate samplers per stage at `s<n>`, heaps directly
    /// indexed.
    pub fn root_signature(&self, vs: &HostShader, ps: &HostShader) -> Result<RootSignature, String> {
        self.root_signature_for(&[(vs, VERTEX), (ps, PIXEL)])
    }

    /// The root signature for these stages (each with its `D3D12_SHADER_VISIBILITY`): user data
    /// of stage k is root parameter k, root views follow.
    pub fn root_signature_for(&self, stages: &[(&HostShader, u32)]) -> Result<RootSignature, String> {
        let mut params: Vec<RootParam> = stages
            .iter()
            .map(|&(s, vis)| RootParam {
                kind: Kind::Constants {
                    reg: 0,
                    space: super::USER_DATA_SPACE,
                    count: s.user_data_dwords().max(1),
                },
                vis,
            })
            .collect();
        // By slot, then kind.
        let mut views: Vec<(u8, u32)> = stages
            .iter()
            .flat_map(|(s, _)| {
                let cbvs = s.root_cbvs.iter().map(|&r| (r, CBV));
                let srvs = s.root_srvs.iter().map(|&r| (r, SRV));
                cbvs.chain(srvs).chain(s.root_uavs.iter().map(|&r| (r, UAV)))
            })
            .collect();
        views.sort_unstable();
        views.dedup();
        params.extend(views.into_iter().map(|(slot, ty)| RootParam {
            kind: Kind::View {
                ty,
                reg: u32::from(slot),
                space: super::ROOT_CBV_SPACE,
                flags: 0,
            },
            vis: ALL,
        }));
        let samplers = stages
            .iter()
            .flat_map(|&(s, vis)| {
                s.static_samplers.iter().enumerate().map(move |(n, d)| larp_vk::StaticSampler {
                    filter: d.filter,
                    address: d.address,
                    mip_lod_bias: d.mip_lod_bias,
                    max_anisotropy: d.max_anisotropy,
                    comparison: d.comparison,
                    border: d.border,
                    min_lod: d.min_lod,
                    max_lod: d.max_lod,
                    reg: n as u32,
                    space: super::SAMPLER_SPACE,
                    vis,
                    flags: 0,
                })
            })
            .collect();
        let desc = RootDesc {
            version: 2,
            flags: ROOT_FLAGS,
            params,
            samplers,
        };
        RootSignature::new(&self.heaps, desc).map_err(err)
    }

    /// A compute pipeline; user data is root parameter 0.
    pub fn compute_pipeline(&self, cs: &HostShader) -> Result<(RootSignature, Pipeline), String> {
        let root = self.root_signature_for(&[(cs, ALL)])?;
        let pso = self.compute_pipeline_with(&root, cs)?;
        Ok((root, pso))
    }

    pub fn compute_pipeline_with(
        &self,
        root: &RootSignature,
        cs: &HostShader,
    ) -> Result<Pipeline, String> {
        let code = code(cs)?;
        let layout = root.layout(&bound([cs])?).map_err(err)?;
        let _zone = larp_tracy::zone!("pipeline: create (compute)");
        Pipeline::compute(&self.device, &layout.vk, code.spirv, code.wave_size).map_err(err)
    }

    /// A graphics pipeline from a vertex and a pixel shader, with float or
    /// integer 32-bit targets as the pixel shader writes them.
    pub fn pipeline(
        &self,
        vs: &HostShader,
        ps: &HostShader,
    ) -> Result<(RootSignature, Pipeline), String> {
        let root = self.root_signature(vs, ps)?;
        let pso = self.pipeline_with(&root, vs, ps)?;
        Ok((root, pso))
    }

    /// A graphics pipeline with the given root signature; vertex inputs
    /// packed in register order, each at the location of its semantic.
    pub fn pipeline_with(
        &self,
        root: &RootSignature,
        vs: &HostShader,
        ps: &HostShader,
    ) -> Result<Pipeline, String> {
        let located = reflect::inputs(&vs.spirv);
        let mut offset = 0;
        let mut inputs = Vec::new();
        for e in vs.signature.inputs.iter().filter(|e| e.kind == 0) {
            let format = format(e);
            let at = offset;
            offset += 4 * u32::from(e.cols.clamp(1, 4));
            let name = e.name.to_ascii_uppercase();
            let indexed = format!("{name}{}", e.index);
            let location = located
                .iter()
                .find(|(n, _)| *n == indexed || (e.index == 0 && *n == name))
                .map(|&(_, l)| l);
            // An element the program does not read is left out, as D3D12 leaves it unread.
            if let Some(location) = location {
                inputs.push(VertexInput {
                    location,
                    slot: 0,
                    format,
                    offset: at,
                    per_instance: false,
                    step_rate: 0,
                });
            }
        }
        let (targets, depth_format, depth_stencil) = targets(ps);
        self.graphics(root, &[vs, ps], &GraphicsDesc {
            vertex: Some(code(vs)?),
            pixel: Some(code(ps)?),
            inputs: &inputs,
            depth_stencil,
            targets: &targets,
            depth_format,
            ..Self::graphics_defaults()
        })
    }

    /// A mesh pipeline from a mesh and a pixel shader (user data of the mesh
    /// stage is root parameter 0, the pixel stage's 1).
    pub fn mesh_pipeline(
        &self,
        ms: &HostShader,
        ps: &HostShader,
    ) -> Result<(RootSignature, Pipeline), String> {
        let root = self.root_signature_for(&[(ms, MESH), (ps, PIXEL)])?;
        let pso = self.mesh_pipeline_with(&root, ms, ps)?;
        Ok((root, pso))
    }

    /// A mesh pipeline with the given root signature, with the targets [`Host::pipeline_with`]
    /// would use.
    pub fn mesh_pipeline_with(
        &self,
        root: &RootSignature,
        ms: &HostShader,
        ps: &HostShader,
    ) -> Result<Pipeline, String> {
        let (targets, depth_format, depth_stencil) = targets(ps);
        self.graphics(root, &[ms, ps], &GraphicsDesc {
            mesh: Some(code(ms)?),
            pixel: Some(code(ps)?),
            depth_stencil,
            targets: &targets,
            depth_format,
            ..Self::graphics_defaults()
        })
    }

    /// No culling: the state the checks make pipelines with.
    fn graphics_defaults() -> GraphicsDesc<'static> {
        GraphicsDesc {
            rasterizer: larp_vk::Rasterizer {
                cull: vk::CullModeFlags::NONE,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn graphics(
        &self,
        root: &RootSignature,
        programs: &[&HostShader],
        desc: &GraphicsDesc<'_>,
    ) -> Result<Pipeline, String> {
        let layout = root.layout(&bound(programs.iter().copied())?).map_err(err)?;
        let _zone = larp_tracy::zone!("pipeline: create (graphics)");
        Pipeline::graphics(&self.device, &layout.vk, desc).map_err(err)
    }
}

/// A vertex shader that feeds `ps`'s inputs (zeros) and a position.
pub fn stub_vs(ps: &HostShader) -> Result<HostShader, String> {
    let mut outputs: Vec<SigElement> = ps
        .signature
        .inputs
        .iter()
        .filter(|e| matches!(e.kind, 0 | 3 | 6 | 7))
        .cloned()
        .collect();
    if !outputs.iter().any(|e| e.kind == 3) {
        let row = outputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        });
    }
    Ok(super::for_vulkan(|| stub(false, outputs)))
}

/// A pixel shader that reads nothing and writes target 0.
pub fn stub_ps() -> HostShader {
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    super::for_vulkan(|| stub(true, vec![target]))
}

fn stub(pixel: bool, outputs: Vec<SigElement>) -> HostShader {
    use super::bitcode::{Attr, Term};
    let mut s = super::shader::Shader::new(pixel);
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
    s.outputs = outputs
        .into_iter()
        .map(|mut e| {
            e.usage = (1 << e.cols) - 1;
            e
        })
        .collect();
    s.m.terminate(b, Term::Ret);
    let signature = super::Signature { inputs: s.inputs.clone(), outputs: s.outputs.clone() };
    let (dxil, spirv) = super::written(s).expect("a stub writes as SPIR-V");
    HostShader {
        signature,
        stage: if pixel {
            crate::native::HwStage::Ps
        } else {
            crate::native::HwStage::Vs
        },
        dxil,
        spirv,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        raw_views: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stubs make a graphics pipeline on whatever device there is (lavapipe in CI).
    #[test]
    fn stub_pipeline() {
        let host = match Host::with_software(true) {
            Ok(h) => h,
            Err(e) => return eprintln!("no Vulkan device, skipped: {e}"),
        };
        let ps = stub_ps();
        assert!(ps.dxil.is_empty() && !ps.spirv.is_empty());
        let vs = stub_vs(&ps).unwrap();
        host.pipeline(&vs, &ps).unwrap();
    }
}
