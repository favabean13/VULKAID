//! `ExecuteIndirect` of the four signatures the layer and the title use, one argument each:
//! draws, indexed draws, mesh dispatches and dispatches. Their argument records are laid out as
//! Vulkan's are (`VkDrawIndirectCommand` and its kin), so the buffers are read as they are.
//!
//! Vulkan counts draws from a buffer (`vkCmdDrawIndirectCount` and its kin) but not dispatches:
//! a dispatch signature with a count buffer first runs a small program
//! (`larp-spirv`'s `vk.count_dispatch`) that copies the records into the list's scratch memory
//! with those past the count made empty, then dispatches each.

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};
use crate::list::List;
use crate::memory::{Buffer, HeapKind};

/// The argument of a command signature (`D3D12_INDIRECT_ARGUMENT_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Indirect {
    /// `DRAW`: 16-byte records.
    Draw,
    /// `DRAW_INDEXED`: 20-byte records.
    DrawIndexed,
    /// `DISPATCH_MESH`: 12-byte records.
    Mesh,
    /// `DISPATCH`: 12-byte records.
    Dispatch,
}

impl Indirect {
    /// From a `D3D12_INDIRECT_ARGUMENT_TYPE` (none for another argument).
    pub fn from_d3d12(ty: u32) -> Option<Self> {
        Some(match ty {
            0 => Self::Draw,
            1 => Self::DrawIndexed,
            2 => Self::Dispatch,
            10 => Self::Mesh,
            _ => return None,
        })
    }

    /// The bytes of one record.
    pub fn bytes(self) -> u32 {
        match self {
            Self::Draw => 16,
            Self::DrawIndexed => 20,
            Self::Mesh | Self::Dispatch => 12,
        }
    }
}

/// `vk.count_dispatch`'s push constants.
#[repr(C)]
struct Push {
    from: u64,
    count: u64,
    to: u64,
    stride: u32,
    max: u32,
}

/// `vk.count_dispatch`'s group width.
const GROUP: u32 = 64;

/// The pipeline of `vk.count_dispatch`, made at its first use and kept by the device.
pub(crate) struct CountDispatch {
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
}

impl CountDispatch {
    /// With descriptor heaps the pipeline has no layout and reads its push constants from push
    /// data: a pipeline made with a layout may not run in a list that binds heaps (the
    /// extension makes the two models exclusive, and the heaps read as poison after one ran).
    fn new(device: &Device) -> Result<Self> {
        let d = &device.raw;
        let heaps = device.heap.is_some();
        let layout = if heaps {
            vk::PipelineLayout::null()
        } else {
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(size_of::<Push>() as u32)];
            let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range);
            unsafe { d.create_pipeline_layout(&info, None) }
                .map_err(vk_err("vkCreatePipelineLayout"))?
        };
        let code = larp_spirv::module("vk.count_dispatch")
            .ok_or_else(|| Error::Other("vk.count_dispatch is not among the modules".into()))?;
        let mut module = vk::ShaderModuleCreateInfo::default().code(code);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .name(c"main")
            .push_next(&mut module);
        let mut flags = vk::PipelineCreateFlags2CreateInfoKHR::default()
            .flags(crate::heapapi::PIPELINE_CREATE_2_DESCRIPTOR_HEAP);
        let mut info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        if heaps {
            info = info.push_next(&mut flags);
        }
        match unsafe { d.create_compute_pipelines(device.pipeline_cache, &[info], None) } {
            Ok(p) => Ok(Self {
                layout,
                pipeline: p[0],
            }),
            Err((_, e)) => {
                if !heaps {
                    unsafe { d.destroy_pipeline_layout(layout, None) };
                }
                Err(vk_err("vkCreateComputePipelines")(e))
            }
        }
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            if self.layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.layout, None);
            }
        }
    }
}

impl Device {
    /// The pipeline of `vk.count_dispatch`.
    fn count_dispatch(&self) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
        let mut made = self
            .count_dispatch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if made.is_none() {
            *made = Some(CountDispatch::new(self)?);
        }
        let c = made.as_ref().expect("made above");
        Ok((c.layout, c.pipeline))
    }
}

/// Memory a list writes for itself while it records (dispatch records), kept until the list
/// begins again: the largest buffer is kept and reused.
#[derive(Default)]
pub(crate) struct Scratch {
    buffers: Vec<Buffer>,
    used: u64,
}

impl Scratch {
    /// Recording begins again (the list's last submission has finished).
    pub fn reset(&mut self) {
        if self.buffers.len() > 1 {
            let last = self.buffers.pop().expect("more than one");
            self.buffers.clear();
            self.buffers.push(last);
        }
        self.used = 0;
    }

    /// `bytes` bytes, aligned to 16: their buffer and offset.
    fn take(&mut self, device: &std::sync::Arc<Device>, bytes: u64) -> Result<(&Buffer, u64)> {
        let fits = self
            .buffers
            .last()
            .is_some_and(|b| self.used + bytes <= b.size);
        if !fits {
            let size = (bytes.max(64 << 10)).max(self.buffers.last().map_or(0, |b| b.size * 2));
            self.buffers
                .push(Buffer::committed(device, HeapKind::Default, size)?);
            self.used = 0;
        }
        let at = self.used;
        self.used = (at + bytes).next_multiple_of(16);
        Ok((self.buffers.last().expect("pushed above"), at))
    }
}

impl List {
    /// `ExecuteIndirect`: `max` records of `kind`, `stride` bytes apart from `offset` in
    /// `arguments` (in [`State::IndirectArgument`](crate::State)), or as many as the 32-bit count
    /// at its offset in the count buffer if that is fewer.
    pub fn execute_indirect(
        &mut self,
        kind: Indirect,
        stride: u32,
        max: u32,
        arguments: &Buffer,
        offset: u64,
        count: Option<(&Buffer, u64)>,
    ) -> Result<()> {
        self.flush_barriers();
        if max == 0 {
            return Ok(());
        }
        self.crumb("ExecuteIndirect");
        let stride = stride.max(kind.bytes());
        let device = self.device.clone();
        let d = &device.raw;
        match kind {
            Indirect::Draw | Indirect::DrawIndexed => {
                if kind == Indirect::DrawIndexed && !self.has_index_buffer() {
                    tracing::warn!("indexed draws without an index buffer: not drawn");
                    return Ok(());
                }
                if !self.before_draw() {
                    return Ok(());
                }
                let (buffer, raw) = (arguments.raw, self.raw);
                unsafe {
                    match (kind, count) {
                        (Indirect::Draw, None) => {
                            d.cmd_draw_indirect(raw, buffer, offset, max, stride)
                        }
                        (Indirect::Draw, Some((c, at))) => {
                            d.cmd_draw_indirect_count(raw, buffer, offset, c.raw, at, max, stride)
                        }
                        (_, None) => d.cmd_draw_indexed_indirect(raw, buffer, offset, max, stride),
                        (_, Some((c, at))) => d.cmd_draw_indexed_indirect_count(
                            raw, buffer, offset, c.raw, at, max, stride,
                        ),
                    }
                }
            }
            Indirect::Mesh => {
                let Some(mesh) = device.mesh.clone() else {
                    return Ok(());
                };
                if !self.before_draw() {
                    return Ok(());
                }
                unsafe {
                    match count {
                        None => mesh.cmd_draw_mesh_tasks_indirect(
                            self.raw,
                            arguments.raw,
                            offset,
                            max,
                            stride,
                        ),
                        Some((c, at)) => mesh.cmd_draw_mesh_tasks_indirect_count(
                            self.raw,
                            arguments.raw,
                            offset,
                            c.raw,
                            at,
                            max,
                            stride,
                        ),
                    }
                }
            }
            Indirect::Dispatch => {
                self.end_pass();
                let Some((c, at)) = count else {
                    for i in 0..u64::from(max) {
                        unsafe {
                            d.cmd_dispatch_indirect(
                                self.raw,
                                arguments.raw,
                                offset + i * u64::from(stride),
                            )
                        };
                    }
                    return Ok(());
                };
                let (layout, pipeline) = device.count_dispatch()?;
                let bytes = u64::from(max) * 12;
                let raw = self.raw;
                let (scratch, to) = self.scratch.take(&device, bytes)?;
                let (scratch, scratch_address) = (scratch.raw, scratch.address + to);
                let push = Push {
                    from: arguments.address + offset,
                    count: c.address + at,
                    to: scratch_address,
                    stride,
                    max,
                };
                // what wrote the records and the count, before the program reads them; then
                // its records, before the dispatches read them
                let before = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
                let after = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                    .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
                unsafe {
                    d.cmd_pipeline_barrier2(
                        raw,
                        &vk::DependencyInfo::default().memory_barriers(&before),
                    );
                    d.cmd_bind_pipeline(raw, vk::PipelineBindPoint::COMPUTE, pipeline);
                    let bytes = std::slice::from_raw_parts(
                        (&raw const push).cast::<u8>(),
                        size_of::<Push>(),
                    );
                    if let Some(heap) = &device.heap {
                        // (the push data the bound program had, whose first bytes these replace,
                        // is pushed again below)
                        let info = crate::heapapi::PushDataInfo {
                            s_type: crate::heapapi::st::PUSH_DATA_INFO,
                            p_next: std::ptr::null(),
                            offset: 0,
                            data: crate::heapapi::HostAddressRangeConst {
                                address: bytes.as_ptr().cast(),
                                size: bytes.len(),
                            },
                        };
                        (heap.fns.push_data)(raw, &info);
                    } else {
                        d.cmd_push_constants(raw, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
                    }
                    d.cmd_dispatch(raw, max.div_ceil(GROUP), 1, 1);
                    d.cmd_pipeline_barrier2(
                        raw,
                        &vk::DependencyInfo::default().memory_barriers(&after),
                    );
                    // the program the title bound, back (its descriptor sets stay bound: binding
                    // a pipeline disturbs none; its push data, which the constants replaced, is
                    // pushed again)
                    if let Some(p) = self.compute_pipeline {
                        d.cmd_bind_pipeline(raw, vk::PipelineBindPoint::COMPUTE, p);
                    }
                }
                self.push_compute_again();
                unsafe {
                    for i in 0..u64::from(max) {
                        self.device
                            .raw
                            .cmd_dispatch_indirect(raw, scratch, to + i * 12);
                    }
                }
            }
        }
        Ok(())
    }
}
