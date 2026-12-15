//! Pipelines from translated programs: compute pipelines, and graphics pipelines from a D3D12
//! pipeline description's state ([`GraphicsDesc`]), drawn with dynamic rendering.
//!
//! What D3D12 sets on the command list rather than in the pipeline stays dynamic here:
//! viewports and scissors (any number), the stencil reference, the blend factor, the depth
//! bounds, the primitive topology within its type, and the vertex buffers' strides.

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};
use crate::root::RootLayout;

pub struct Pipeline {
    device: Arc<Device>,
    pub raw: vk::Pipeline,
    pub bind_point: vk::PipelineBindPoint,
    pub root: Arc<RootLayout>,
    /// A mesh pipeline (no vertex input, topology or restart to set).
    pub mesh: bool,
    /// D3D12's `IBStripCutValue`: strips restart at the all-ones index.
    pub strip_cut: bool,
    /// The vertex buffer slots its inputs read, a bit each.
    pub slots: u32,
}

/// A program of one stage: SPIR-V with entry point `main`, and the subgroup size it was
/// translated for (`HostShader::wave_size`).
#[derive(Debug, Clone, Copy)]
pub struct ShaderCode<'a> {
    pub spirv: &'a [u32],
    pub wave_size: Option<u32>,
}

/// One input element of a D3D12 input layout, with the location the vertex program reads it at
/// (its input signature's register).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexInput {
    pub location: u32,
    /// `InputSlot`.
    pub slot: u32,
    pub format: vk::Format,
    /// The byte offset in its slot's vertex, `APPEND_ALIGNED_ELEMENT` worked out.
    pub offset: u32,
    /// `PER_INSTANCE_DATA`, and `InstanceDataStepRate`.
    pub per_instance: bool,
    pub step_rate: u32,
}

/// `D3D12_RASTERIZER_DESC`.
#[derive(Debug, Clone, Copy)]
pub struct Rasterizer {
    pub fill: vk::PolygonMode,
    pub cull: vk::CullModeFlags,
    pub front_counter_clockwise: bool,
    pub depth_bias: i32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
    pub depth_clip: bool,
    /// `ConservativeRaster` (over-estimating, where the device has it).
    pub conservative: bool,
}

impl Default for Rasterizer {
    fn default() -> Self {
        Self {
            fill: vk::PolygonMode::FILL,
            cull: vk::CullModeFlags::BACK,
            front_counter_clockwise: false,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip: true,
            conservative: false,
        }
    }
}

/// `D3D12_DEPTH_STENCILOP_DESC`.
#[derive(Debug, Clone, Copy)]
pub struct StencilFace {
    pub fail: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub compare: vk::CompareOp,
}

impl Default for StencilFace {
    fn default() -> Self {
        Self {
            fail: vk::StencilOp::KEEP,
            depth_fail: vk::StencilOp::KEEP,
            pass: vk::StencilOp::KEEP,
            compare: vk::CompareOp::ALWAYS,
        }
    }
}

/// `D3D12_DEPTH_STENCIL_DESC1`.
#[derive(Debug, Clone, Copy)]
pub struct DepthStencil {
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub stencil_test: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front: StencilFace,
    pub back: StencilFace,
    /// `DepthBoundsTestEnable` (where the device has the test).
    pub depth_bounds: bool,
}

impl Default for DepthStencil {
    fn default() -> Self {
        Self {
            depth_test: true,
            depth_write: true,
            depth_compare: vk::CompareOp::LESS,
            stencil_test: false,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            front: StencilFace::default(),
            back: StencilFace::default(),
            depth_bounds: false,
        }
    }
}

/// `D3D12_RENDER_TARGET_BLEND_DESC`.
#[derive(Debug, Clone, Copy)]
pub struct TargetBlend {
    pub enable: bool,
    pub src: vk::BlendFactor,
    pub dst: vk::BlendFactor,
    pub op: vk::BlendOp,
    pub src_alpha: vk::BlendFactor,
    pub dst_alpha: vk::BlendFactor,
    pub op_alpha: vk::BlendOp,
    pub write_mask: vk::ColorComponentFlags,
}

impl Default for TargetBlend {
    fn default() -> Self {
        Self {
            enable: false,
            src: vk::BlendFactor::ONE,
            dst: vk::BlendFactor::ZERO,
            op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ONE,
            dst_alpha: vk::BlendFactor::ZERO,
            op_alpha: vk::BlendOp::ADD,
            write_mask: vk::ColorComponentFlags::RGBA,
        }
    }
}

/// `D3D12_BLEND_DESC`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Blend {
    pub alpha_to_coverage: bool,
    /// `IndependentBlendEnable`: else every target blends as target 0.
    pub independent: bool,
    /// Target 0's `LogicOpEnable` and `LogicOp`: the logic operation of every target.
    pub logic_op: Option<vk::LogicOp>,
    pub targets: [TargetBlend; 8],
}

/// A D3D12 graphics pipeline description's state, in Vulkan's terms (`crate::d3d12` and
/// `crate::format` turn D3D12's values into these). A pipeline has a vertex program and
/// optionally a geometry one, or a mesh program; and a pixel program, or none (depth only).
#[derive(Debug, Clone)]
pub struct GraphicsDesc<'a> {
    pub vertex: Option<ShaderCode<'a>>,
    pub geometry: Option<ShaderCode<'a>>,
    pub mesh: Option<ShaderCode<'a>>,
    pub pixel: Option<ShaderCode<'a>>,
    pub inputs: &'a [VertexInput],
    /// A topology of the `PrimitiveTopologyType` (`crate::d3d12::topology_type`).
    pub topology: vk::PrimitiveTopology,
    /// `IBStripCutValue` other than `DISABLED`.
    pub strip_cut: bool,
    pub rasterizer: Rasterizer,
    pub depth_stencil: DepthStencil,
    pub blend: Blend,
    pub sample_mask: u32,
    pub samples: u32,
    /// `RTVFormats`, `UNDEFINED` where a target is left out.
    pub targets: &'a [vk::Format],
    /// `DSVFormat` (the depth image's format), `UNDEFINED` for none.
    pub depth_format: vk::Format,
}

impl Default for GraphicsDesc<'_> {
    fn default() -> Self {
        Self {
            vertex: None,
            geometry: None,
            mesh: None,
            pixel: None,
            inputs: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            strip_cut: false,
            rasterizer: Rasterizer::default(),
            depth_stencil: DepthStencil::default(),
            blend: Blend::default(),
            sample_mask: u32::MAX,
            samples: 1,
            targets: &[],
            depth_format: vk::Format::UNDEFINED,
        }
    }
}

/// Shader modules made for one pipeline, destroyed with it made.
struct Modules<'d> {
    device: &'d Device,
    made: Vec<vk::ShaderModule>,
}

impl Modules<'_> {
    fn make(&mut self, spirv: &[u32]) -> Result<vk::ShaderModule> {
        let module = unsafe {
            self.device
                .raw
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
        }
        .map_err(vk_err("vkCreateShaderModule"))?;
        self.made.push(module);
        Ok(module)
    }
}

impl Drop for Modules<'_> {
    fn drop(&mut self) {
        for &m in &self.made {
            unsafe { self.device.raw.destroy_shader_module(m, None) };
        }
    }
}

/// The width of a compute program's group: its `LocalSize` execution mode's x.
fn group_width(spirv: &[u32]) -> Option<u32> {
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_FUNCTION: u32 = 54;
    const LOCAL_SIZE: u32 = 17;
    let mut at = 5;
    while at < spirv.len() {
        let count = (spirv[at] >> 16) as usize;
        match spirv[at] & 0xffff {
            _ if count == 0 || at + count > spirv.len() => return None,
            OP_EXECUTION_MODE if count >= 6 && spirv[at + 2] == LOCAL_SIZE => {
                return Some(spirv[at + 3]);
            }
            // (execution modes come before every function)
            OP_FUNCTION => return None,
            _ => {}
        }
        at += count;
    }
    None
}

/// Whether the device runs programs of `stage` in subgroups of `w` lanes on request; `Err` where
/// it cannot and the program needs them (compute: its groups' shapes rely on it).
fn wave_size_fits(device: &Device, stage: vk::ShaderStageFlags, w: u32) -> Result<bool> {
    let (lo, hi) = device.caps.subgroup_sizes;
    if (lo..=hi).contains(&w) && device.caps.subgroup_size_stages.contains(stage) {
        return Ok(true);
    }
    if lo == hi && lo == w {
        // (the only size there is)
        return Ok(false);
    }
    if stage == vk::ShaderStageFlags::COMPUTE {
        return Err(Error::Other(format!(
            "a program of {w}-lane waves on a device of {lo} to {hi}"
        )));
    }
    tracing::warn!(
        ?stage,
        "a program of {w}-lane waves on a device that runs {lo} to {hi} there, not on request"
    );
    Ok(false)
}

/// The `VkPipelineCreateFlags2` of a pipeline bound as `root` lays out: made with descriptor
/// heaps (its layout null), where it is.
fn heap_flags(root: &RootLayout) -> vk::PipelineCreateFlags2KHR {
    if root.heap.is_some() {
        crate::heapapi::PIPELINE_CREATE_2_DESCRIPTOR_HEAP
    } else {
        vk::PipelineCreateFlags2KHR::empty()
    }
}

impl Pipeline {
    /// A compute pipeline of `spirv` (entry point `main`) bound as `root` lays out. With
    /// `wave_size`, the program runs in subgroups of exactly that many lanes, every one full
    /// (`HostShader::wave_size`; D3D12's `WaveSize`).
    pub fn compute(
        device: &Arc<Device>,
        root: &Arc<RootLayout>,
        spirv: &[u32],
        wave_size: Option<u32>,
    ) -> Result<Self> {
        let mut modules = Modules {
            device,
            made: Vec::new(),
        };
        let module = modules.make(spirv)?;
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if let Some(w) = wave_size
            && wave_size_fits(device, vk::ShaderStageFlags::COMPUTE, w)?
        {
            size = size.required_subgroup_size(w);
            stage = stage.push_next(&mut size);
            // Full subgroups only where the group's width is whole waves, as Vulkan allows them
            // (a group narrower than a wave is one partial wave, as on D3D12).
            if group_width(spirv).is_some_and(|x| x % w == 0) {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
        }
        let mut mapping = root
            .heap
            .as_ref()
            .map(|h| crate::heapapi::ShaderMappingInfo::new(&h.mappings));
        if let Some(m) = &mut mapping {
            stage = stage.push_next(m);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(root.layout);
        let raw = crate::binary::make(
            device,
            heap_flags(root),
            info.p_next,
            "vkCreateComputePipelines",
            |cache, next| {
                let mut info = info;
                info.p_next = next;
                unsafe { device.raw.create_compute_pipelines(cache, &[info], None) }
                    .map(|p| p[0])
                    .map_err(|(_, e)| e)
            },
            |next, key| {
                let mut info = info;
                info.p_next = next;
                key((&raw mut info).cast())
            },
        )?;
        Ok(Self {
            device: device.clone(),
            raw,
            bind_point: vk::PipelineBindPoint::COMPUTE,
            root: root.clone(),
            mesh: false,
            strip_cut: false,
            slots: 0,
        })
    }

    /// A graphics pipeline of `desc`, bound as `root` lays out (`CreateGraphicsPipelineState`,
    /// or a stream with a mesh program).
    pub fn graphics(
        device: &Arc<Device>,
        root: &Arc<RootLayout>,
        desc: &GraphicsDesc<'_>,
    ) -> Result<Self> {
        let caps = &device.caps;
        let mesh = desc.mesh.is_some();
        if mesh == desc.vertex.is_some() {
            return Err(Error::Other(
                "a graphics pipeline has a vertex program or a mesh one".into(),
            ));
        }
        if mesh && (!caps.mesh_shader || desc.geometry.is_some()) {
            return Err(Error::Other(
                "a mesh pipeline, on a device without mesh programs or with a geometry one".into(),
            ));
        }
        if desc.topology == vk::PrimitiveTopology::PATCH_LIST {
            return Err(Error::Other("tessellation is not translated".into()));
        }
        if desc.inputs.iter().any(|e| e.slot >= 32) {
            return Err(Error::Other("a vertex buffer slot past 31".into()));
        }
        if desc.targets.len() > 8 {
            return Err(Error::Other("more than 8 render targets".into()));
        }

        // The stages, with the subgroup sizes they were translated for.
        let mut modules = Modules {
            device,
            made: Vec::new(),
        };
        // A pixel program behind a mesh program reads its per-primitive outputs as such.
        let linked = match (desc.mesh, desc.pixel) {
            (Some(m), Some(p)) => crate::link::per_primitive(m.spirv, p.spirv),
            _ => None,
        };
        // Dual-source blending (target 0 blends with a second source): the pixel program's
        // second output read as that source.
        let src1 = |f: vk::BlendFactor| {
            matches!(
                f,
                vk::BlendFactor::SRC1_COLOR
                    | vk::BlendFactor::ONE_MINUS_SRC1_COLOR
                    | vk::BlendFactor::SRC1_ALPHA
                    | vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
            )
        };
        let t0 = &desc.blend.targets[0];
        let dual = t0.enable
            && [t0.src, t0.dst, t0.src_alpha, t0.dst_alpha]
                .into_iter()
                .any(src1);
        let dual = desc
            .pixel
            .filter(|_| dual)
            .and_then(|p| crate::link::dual_source(linked.as_deref().unwrap_or(p.spirv)));
        let pixel = desc.pixel.map(|p| ShaderCode {
            spirv: dual.as_deref().or(linked.as_deref()).unwrap_or(p.spirv),
            ..p
        });
        // The stage before the pixel program with an output at each location it reads.
        let filled = match (desc.geometry.or(desc.vertex), desc.pixel) {
            (Some(b), Some(p)) if desc.mesh.is_none() => {
                crate::link::fill_outputs(b.spirv, p.spirv)
            }
            _ => None,
        };
        let before = desc.geometry.or(desc.vertex).map(|c| ShaderCode {
            spirv: filled.as_deref().unwrap_or(c.spirv),
            ..c
        });
        let (vertex, geometry) = match desc.geometry {
            Some(_) => (desc.vertex, before),
            None => (before, None),
        };
        let programs = [
            (vk::ShaderStageFlags::VERTEX, vertex),
            (vk::ShaderStageFlags::MESH_EXT, desc.mesh),
            (vk::ShaderStageFlags::GEOMETRY, geometry),
            (vk::ShaderStageFlags::FRAGMENT, pixel),
        ];
        let mut sizes = Vec::new();
        let mut stages = Vec::new();
        for (stage, code) in programs {
            let Some(code) = code else { continue };
            let module = modules.make(code.spirv)?;
            let fits = match code.wave_size {
                Some(w) => wave_size_fits(device, stage, w)?.then_some(w),
                None => None,
            };
            stages.push((stage, module, fits));
        }
        let mut mappings: Vec<_> = stages
            .iter()
            .filter_map(|_| {
                root.heap
                    .as_ref()
                    .map(|h| crate::heapapi::ShaderMappingInfo::new(&h.mappings))
            })
            .collect();
        sizes.extend(stages.iter().map(|&(_, _, w)| {
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(w.unwrap_or(0))
        }));
        let mut mapping_iter = mappings.iter_mut();
        let stage_infos: Vec<_> = stages
            .iter()
            .zip(sizes.iter_mut())
            .map(|(&(stage, module, w), size)| {
                let mut info = vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main");
                if let Some(m) = mapping_iter.next() {
                    info = info.push_next(m);
                }
                if w.is_some() {
                    info.push_next(size)
                } else {
                    info
                }
            })
            .collect();

        // Vertex input: one binding per slot, its stride set with the vertex buffers.
        let mut bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
        let mut divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = Vec::new();
        for e in desc.inputs {
            if bindings.iter().any(|b| b.binding == e.slot) {
                continue;
            }
            let rate = if e.per_instance {
                vk::VertexInputRate::INSTANCE
            } else {
                vk::VertexInputRate::VERTEX
            };
            bindings.push(vk::VertexInputBindingDescription {
                binding: e.slot,
                stride: 0,
                input_rate: rate,
            });
            if e.per_instance && e.step_rate != 1 {
                if caps.instance_step_rate {
                    divisors.push(vk::VertexInputBindingDivisorDescriptionKHR {
                        binding: e.slot,
                        divisor: e.step_rate,
                    });
                } else {
                    tracing::warn!(
                        slot = e.slot,
                        step_rate = e.step_rate,
                        "instance data stepped by other than one instance, on a device that \
                         steps by one"
                    );
                }
            }
        }
        let attributes: Vec<_> = desc
            .inputs
            .iter()
            .map(|e| vk::VertexInputAttributeDescription {
                location: e.location,
                binding: e.slot,
                format: e.format,
                offset: e.offset,
            })
            .collect();
        let mut divisor_info = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
            .vertex_binding_divisors(&divisors);
        let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        if !divisors.is_empty() {
            vertex_input = vertex_input.push_next(&mut divisor_info);
        }
        let input_assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(desc.topology);

        let viewport = vk::PipelineViewportStateCreateInfo::default();

        // Rasterizer. D3D12 clamps depth to the viewport's range always, and clips by its
        // `DepthClipEnable`: with VK_EXT_depth_clip_enable, so here; without, a pipeline that
        // does not clip clamps.
        let r = &desc.rasterizer;
        let mut clip = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
            .depth_clip_enable(r.depth_clip);
        let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
        let biased = r.depth_bias != 0 || r.slope_scaled_depth_bias != 0.0;
        let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(caps.depth_clip || !r.depth_clip)
            .polygon_mode(r.fill)
            .cull_mode(r.cull)
            .front_face(if r.front_counter_clockwise {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            })
            .depth_bias_enable(biased)
            .depth_bias_constant_factor(r.depth_bias as f32)
            .depth_bias_clamp(r.depth_bias_clamp)
            .depth_bias_slope_factor(r.slope_scaled_depth_bias)
            .line_width(1.0);
        if caps.depth_clip {
            raster = raster.push_next(&mut clip);
        }
        // D3D12's constant bias is in the depth format's least step (2^-24 for D24, 2^(e-23)
        // for D32), exactly; Vulkan leaves a fixed-point format's step and the scaling to the
        // driver unless asked.
        let mut exact = vk::DepthBiasRepresentationInfoEXT::default()
            .depth_bias_representation(
                vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORMAT,
            )
            .depth_bias_exact(true);
        if biased && caps.depth_bias_exact {
            raster = raster.push_next(&mut exact);
        }
        if r.conservative {
            if caps.conservative {
                raster = raster.push_next(&mut conservative);
            } else {
                tracing::warn!("conservative rasterization, on a device without it");
            }
        }

        let samples = vk::SampleCountFlags::from_raw(desc.samples.max(1));
        let sample_mask = [desc.sample_mask];
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples)
            .sample_mask(&sample_mask)
            .alpha_to_coverage_enable(desc.blend.alpha_to_coverage);

        // Depth and stencil, as far as the target has them.
        let d = &desc.depth_stencil;
        let aspects = if desc.depth_format == vk::Format::UNDEFINED {
            vk::ImageAspectFlags::empty()
        } else {
            crate::list::aspects(desc.depth_format)
        };
        let has_depth = aspects.contains(vk::ImageAspectFlags::DEPTH);
        let has_stencil = aspects.contains(vk::ImageAspectFlags::STENCIL);
        let face = |f: &StencilFace| vk::StencilOpState {
            fail_op: f.fail,
            pass_op: f.pass,
            depth_fail_op: f.depth_fail,
            compare_op: f.compare,
            compare_mask: u32::from(d.stencil_read_mask),
            write_mask: u32::from(d.stencil_write_mask),
            reference: 0,
        };
        let depth_bounds = has_depth && d.depth_bounds && caps.depth_bounds;
        if has_depth && d.depth_bounds && !caps.depth_bounds {
            tracing::warn!("the depth bounds test, on a device without it: left out");
        }
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(has_depth && d.depth_test)
            .depth_write_enable(has_depth && d.depth_test && d.depth_write)
            .depth_compare_op(d.depth_compare)
            .depth_bounds_test_enable(depth_bounds)
            .stencil_test_enable(has_stencil && d.stencil_test)
            .front(face(&d.front))
            .back(face(&d.back))
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0);

        // Blending: target 0's for all without independent blending; none into a target that
        // cannot blend (integer formats).
        let b = &desc.blend;
        let attachments: Vec<_> = desc
            .targets
            .iter()
            .enumerate()
            .map(|(i, &format)| {
                let t = &b.targets[if b.independent { i } else { 0 }];
                let blends = t.enable
                    && b.logic_op.is_none()
                    && format != vk::Format::UNDEFINED
                    && device
                        .format_features(format)
                        .optimal_tiling_features
                        .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND);
                vk::PipelineColorBlendAttachmentState {
                    blend_enable: blends.into(),
                    src_color_blend_factor: t.src,
                    dst_color_blend_factor: t.dst,
                    color_blend_op: t.op,
                    src_alpha_blend_factor: t.src_alpha,
                    dst_alpha_blend_factor: t.dst_alpha,
                    alpha_blend_op: t.op_alpha,
                    color_write_mask: t.write_mask,
                }
            })
            .collect();
        let blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(b.logic_op.is_some())
            .logic_op(b.logic_op.unwrap_or(vk::LogicOp::COPY))
            .attachments(&attachments);

        let mut dynamic = vec![
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::BLEND_CONSTANTS,
        ];
        if caps.depth_bounds {
            dynamic.push(vk::DynamicState::DEPTH_BOUNDS);
        }
        if !mesh {
            dynamic.extend([
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            ]);
            if !bindings.is_empty() {
                dynamic.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
            }
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);

        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(desc.targets)
            .depth_attachment_format(if has_depth {
                desc.depth_format
            } else {
                vk::Format::UNDEFINED
            })
            .stencil_attachment_format(if has_stencil {
                desc.depth_format
            } else {
                vk::Format::UNDEFINED
            });

        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stage_infos)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(root.layout)
            .push_next(&mut rendering);
        if !mesh {
            info = info
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly);
        }
        let raw = crate::binary::make(
            device,
            heap_flags(root),
            info.p_next,
            "vkCreateGraphicsPipelines",
            |cache, next| {
                let mut info = info;
                info.p_next = next;
                unsafe { device.raw.create_graphics_pipelines(cache, &[info], None) }
                    .map(|p| p[0])
                    .map_err(|(_, e)| e)
            },
            |next, key| {
                let mut info = info;
                info.p_next = next;
                key((&raw mut info).cast())
            },
        )?;
        Ok(Self {
            device: device.clone(),
            raw,
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            root: root.clone(),
            mesh,
            strip_cut: desc.strip_cut,
            slots: bindings.iter().fold(0, |m, b| m | 1 << b.binding.min(31)),
        })
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.device.unname_pipeline(self.raw);
        unsafe { self.device.raw.destroy_pipeline(self.raw, None) };
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn group_width_reads_local_size() {
        // header; OpEntryPoint GLCompute %1 "main"; OpExecutionMode %1 LocalSize 16 2 1; OpFunction
        let words = [
            0x0723_0203,
            0x0001_0600,
            0,
            8,
            0,
            4 << 16 | 15,
            5,
            1,
            u32::from_le_bytes(*b"main"),
            6 << 16 | 16,
            1,
            17,
            16,
            2,
            1,
            5 << 16 | 54,
            2,
            1,
            0,
            3,
        ];
        assert_eq!(super::group_width(&words), Some(16));
        assert_eq!(super::group_width(&words[..9]), None);
    }
}
