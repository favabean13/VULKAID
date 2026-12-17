//! D3D12 heaps and the resources placed in them.
//!
//! A [`Heap`] is one `VkDeviceMemory`; buffers and images are placed at offsets in it as
//! `CreatePlacedResource` places them, or get a heap of their own (`CreateCommittedResource`).
//! Like D3D12's resource heap tier 2, a heap holds buffers and images alike: its memory type is
//! one every buffer and the usual images can live in.
//!
//! Buffers are made for every use a D3D12 buffer may be put to (D3D12 buffers carry no usage);
//! images for every use their D3D12 flags allow, with any compatible format for views
//! (`MUTABLE_FORMAT`: D3D12's typeless formats and views of other formats).

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};

/// D3D12's heap types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeapKind {
    /// `D3D12_HEAP_TYPE_DEFAULT`: card memory.
    Default,
    /// `D3D12_HEAP_TYPE_UPLOAD`: memory the CPU writes and the card reads.
    Upload,
    /// `D3D12_HEAP_TYPE_READBACK`: memory the card writes and the CPU reads (cached).
    Readback,
    /// Card memory the CPU can write (`D3D12_HEAP_TYPE_GPU_UPLOAD`, resizable BAR; NVAPI's CVV
    /// on D3D12). Falls back to [`HeapKind::Upload`] where there is none.
    CardUpload,
}

impl HeapKind {
    fn flags(self) -> &'static [vk::MemoryPropertyFlags] {
        use vk::MemoryPropertyFlags as F;
        const DEFAULT: [F; 1] = [F::DEVICE_LOCAL];
        const UPLOAD: [F; 1] = [F::from_raw(
            F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw(),
        )];
        const READBACK: [F; 2] = [
            F::from_raw(
                F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw() | F::HOST_CACHED.as_raw(),
            ),
            F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw()),
        ];
        const CARD_UPLOAD: [F; 2] = [
            F::from_raw(
                F::DEVICE_LOCAL.as_raw() | F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw(),
            ),
            F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw()),
        ];
        match self {
            HeapKind::Default => &DEFAULT,
            HeapKind::Upload => &UPLOAD,
            HeapKind::Readback => &READBACK,
            HeapKind::CardUpload => &CARD_UPLOAD,
        }
    }

    fn mapped(self) -> bool {
        self != HeapKind::Default
    }
}

pub struct Heap {
    pub(crate) device: Arc<Device>,
    pub raw: vk::DeviceMemory,
    pub size: u64,
    pub kind: HeapKind,
    pub(crate) memory_type: u32,
    /// The CPU's address of the heap's first byte (heaps the CPU reads or writes).
    pub(crate) mapped: *mut u8,
    /// The process's own memory, imported (`crate::host`): not mapped by Vulkan, and only
    /// buffers made for it are placed in it.
    pub imported: bool,
    /// A card heap's buffers over all of its memory, which the lanes' init batch fills with
    /// zeros ([`zero_heaps`]); none for a heap the CPU zeroes or one imported.
    pub(crate) zero: Vec<vk::Buffer>,
}

// (the mapping is plain memory; the heap is used by one owner at a time or read-only)
unsafe impl Send for Heap {}
unsafe impl Sync for Heap {}

/// The memory type of a heap of `kind`, among `types`: one that buffers (`buffer_bits`) and
/// images (`image_bits`) can both use where there is one of the kind's, else one buffers can (as
/// D3D12's upload and readback heaps, which hold buffers alone: NVIDIA's images cannot use the
/// memory the CPU sees). Upload and readback heaps take memory of the system's before the card's
/// memory the CPU maps (resizable BAR, which is the card's and small on some), and a card upload
/// heap the system's where the card has none the CPU maps.
pub(crate) fn choose(
    types: &[vk::MemoryType],
    buffer_bits: u32,
    image_bits: u32,
    kind: HeapKind,
) -> Option<u32> {
    use vk::MemoryPropertyFlags as F;
    let avoid = match kind {
        HeapKind::Upload | HeapKind::Readback => F::DEVICE_LOCAL,
        HeapKind::Default | HeapKind::CardUpload => F::empty(),
    };
    let find = |bits: u32, want: F, avoid: F| {
        (0..types.len() as u32).find(|&i| {
            let f = types[i as usize].property_flags;
            bits >> i & 1 != 0 && f.contains(want) && !f.intersects(avoid)
        })
    };
    let both = buffer_bits & image_bits;
    let fallback: &[F] = if kind == HeapKind::CardUpload {
        HeapKind::Upload.flags()
    } else {
        &[]
    };
    kind.flags().iter().chain(fallback).find_map(|&want| {
        [
            (both, avoid),
            (buffer_bits, avoid),
            (both, F::empty()),
            (buffer_bits, F::empty()),
        ]
        .into_iter()
        .find_map(|(bits, a)| find(bits, want, a))
    })
}

/// Every use a D3D12 buffer may be put to.
pub(crate) fn buffer_usage(device: &Device) -> vk::BufferUsageFlags {
    use vk::BufferUsageFlags as U;
    let mut u = U::TRANSFER_SRC
        | U::TRANSFER_DST
        | U::UNIFORM_TEXEL_BUFFER
        | U::STORAGE_TEXEL_BUFFER
        | U::UNIFORM_BUFFER
        | U::STORAGE_BUFFER
        | U::INDEX_BUFFER
        | U::VERTEX_BUFFER
        | U::INDIRECT_BUFFER
        | U::SHADER_DEVICE_ADDRESS;
    if device.caps.ray_query {
        u |= U::ACCELERATION_STRUCTURE_STORAGE_KHR
            | U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
    u
}

/// The most bytes one buffer that zeroes a heap covers: the least `maxBufferSize` Vulkan 1.3
/// allows.
const ZERO_MOST: u64 = 1 << 30;

/// Buffers over the whole of a card heap's memory (`raw`, `size` bytes of `memory_type`), one
/// per GiB, for the lanes' init batch to fill with zeros ([`zero_heaps`]). A part no buffer can
/// be bound over (a driver that rounds a buffer's size past the heap's end) keeps what the
/// driver gave, said once.
fn zero_buffers(
    device: &Device,
    raw: vk::DeviceMemory,
    memory_type: u32,
    size: u64,
) -> Vec<vk::Buffer> {
    let mut buffers = Vec::new();
    let mut at = 0;
    while at < size {
        let room = size - at;
        let mut len = room.min(ZERO_MOST);
        let mut made = None;
        // (once more in whole units of the buffer's alignment, where its size was rounded up)
        for _ in 0..2 {
            let info = device.shared_buffer(
                vk::BufferCreateInfo::default()
                    .size(len)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST),
            );
            let Ok(b) = (unsafe { device.raw.create_buffer(&info, None) }) else {
                break;
            };
            let req = unsafe { device.raw.get_buffer_memory_requirements(b) };
            let usable = req.memory_type_bits >> memory_type & 1 != 0;
            if usable
                && req.size <= room
                && unsafe { device.raw.bind_buffer_memory(b, raw, at) }.is_ok()
            {
                made = Some(b);
                break;
            }
            unsafe { device.raw.destroy_buffer(b, None) };
            len -= len % req.alignment.max(4);
            if !usable || len == 0 {
                break;
            }
        }
        let Some(b) = made else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    size,
                    at,
                    "a card heap's memory past {at} is not zeroed: no buffer fits over it (said once)"
                );
            });
            break;
        };
        buffers.push(b);
        at += len;
        if len < ZERO_MOST {
            break;
        }
    }
    buffers
}

/// Records into `cmd`, the lanes' init batch, the zeroing of new card heaps' memory, and a
/// barrier after it: what any later command reads or writes there is the zeros (other queues'
/// batches, through the init fence the batch signals).
pub(crate) fn zero_heaps(device: &Device, cmd: vk::CommandBuffer, heaps: &[Arc<Heap>]) {
    let mut any = false;
    for &b in heaps.iter().flat_map(|h| &h.zero) {
        unsafe { device.raw.cmd_fill_buffer(cmd, b, 0, vk::WHOLE_SIZE, 0) };
        any = true;
    }
    if !any {
        return;
    }
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe {
        device
            .raw
            .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after))
    };
}

impl Heap {
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// `CreateHeap`: `size` bytes of `kind`, zeroed as D3D12 zeroes a heap or committed
    /// resource made without `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` (always: the flag does not
    /// reach here). Drivers hand out memory freed before, and what was in it shows where a
    /// title reads what it never wrote. A heap the CPU maps is zeroed by the CPU at once (a
    /// zeroing on the card would come after the CPU's first writes); a card heap by the lanes'
    /// next init batch, which every lane's lists after it wait for (`crate::lanes`). A texture
    /// placed in it then reads the zeros where its first layout leaves the memory as it is
    /// (D3D12 asks render targets and depth buffers to be cleared, discarded or copied to
    /// before they are read anyway).
    pub fn new(device: &Arc<Device>, kind: HeapKind, size: u64) -> Result<Arc<Self>> {
        // The memory types a buffer and a sampled, stored, rendered 2D image can both use.
        let probe = device.shared_buffer(
            vk::BufferCreateInfo::default()
                .size(65536)
                .usage(buffer_usage(device)),
        );
        let info = vk::DeviceBufferMemoryRequirements::default().create_info(&probe);
        let mut req = vk::MemoryRequirements2::default();
        unsafe {
            device
                .raw
                .get_device_buffer_memory_requirements(&info, &mut req)
        };
        let buffer_bits = req.memory_requirements.memory_type_bits;
        let image = device.shared_image(
            vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D {
                    width: 256,
                    height: 256,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(
                    vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::STORAGE
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                ),
        );
        let info = vk::DeviceImageMemoryRequirements::default().create_info(&image);
        let mut req = vk::MemoryRequirements2::default();
        unsafe {
            device
                .raw
                .get_device_image_memory_requirements(&info, &mut req)
        };
        let image_bits = req.memory_requirements.memory_type_bits;
        let memory = &device.memory;
        let types = &memory.memory_types[..memory.memory_type_count as usize];
        let memory_type = choose(types, buffer_bits, image_bits, kind)
            .ok_or_else(|| Error::Other(format!("no memory type for a {kind:?} heap")))?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type)
            .push_next(&mut flags);
        let raw = unsafe { device.raw.allocate_memory(&info, None) }
            .map_err(vk_err("vkAllocateMemory"))?;
        let mapped = if kind.mapped() {
            match unsafe {
                device
                    .raw
                    .map_memory(raw, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => {
                    let p: *mut u8 = p.cast();
                    // SAFETY: the mapping of all `size` bytes, which nothing else sees yet.
                    unsafe { std::ptr::write_bytes(p, 0, size as usize) };
                    p
                }
                Err(e) => {
                    unsafe { device.raw.free_memory(raw, None) };
                    return Err(vk_err("vkMapMemory")(e));
                }
            }
        } else {
            std::ptr::null_mut()
        };
        let zero = if kind.mapped() {
            Vec::new()
        } else {
            zero_buffers(device, raw, memory_type, size)
        };
        let heap = Arc::new(Self {
            device: device.clone(),
            raw,
            size,
            kind,
            memory_type,
            mapped,
            imported: false,
            zero,
        });
        if !heap.zero.is_empty() {
            device.resources.add_new_heap(&heap);
        }
        Ok(heap)
    }

    /// The CPU's view of the heap's bytes (heaps other than [`HeapKind::Default`]).
    pub fn mapped(&self) -> Option<*mut u8> {
        (!self.mapped.is_null()).then_some(self.mapped)
    }

    pub(crate) fn check(
        &self,
        req: &vk::MemoryRequirements,
        offset: u64,
        what: &str,
    ) -> Result<()> {
        if req.memory_type_bits >> self.memory_type & 1 == 0 {
            return Err(Error::Other(format!(
                "{what} cannot live in a {:?} heap's memory type",
                self.kind
            )));
        }
        if !offset.is_multiple_of(req.alignment) || offset + req.size > self.size {
            return Err(Error::Other(format!(
                "{what} of {} bytes (alignment {}) does not fit at {offset} in a heap of {}",
                req.size, req.alignment, self.size
            )));
        }
        Ok(())
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        unsafe {
            for &b in &self.zero {
                self.device.raw.destroy_buffer(b, None);
            }
            if !self.mapped.is_null() && !self.imported {
                self.device.raw.unmap_memory(self.raw);
            }
            self.device.raw.free_memory(self.raw, None);
        }
    }
}

pub struct Buffer {
    pub raw: vk::Buffer,
    pub size: u64,
    /// The buffer's GPU address (`GetGPUVirtualAddress`).
    pub address: u64,
    /// The heap it lies in; none for a reserved buffer, whose memory is mapped tile by tile
    /// (`crate::sparse`).
    pub heap: Option<Arc<Heap>>,
    pub offset: u64,
    pub(crate) device: Arc<Device>,
}

impl Buffer {
    /// `CreatePlacedResource` of a buffer: `size` bytes at `offset` in `heap`.
    pub fn placed(heap: &Arc<Heap>, offset: u64, size: u64) -> Result<Self> {
        let device = &heap.device;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut info = device.shared_buffer(
            vk::BufferCreateInfo::default()
                .size(size)
                .usage(buffer_usage(device)),
        );
        if heap.imported {
            info = info.push_next(&mut external);
        }
        let raw =
            unsafe { device.raw.create_buffer(&info, None) }.map_err(vk_err("vkCreateBuffer"))?;
        let req = unsafe { device.raw.get_buffer_memory_requirements(raw) };
        let bound = heap.check(&req, offset, "a buffer").and_then(|()| {
            unsafe { device.raw.bind_buffer_memory(raw, heap.raw, offset) }
                .map_err(vk_err("vkBindBufferMemory"))
        });
        if let Err(e) = bound {
            unsafe { device.raw.destroy_buffer(raw, None) };
            return Err(e);
        }
        let address = unsafe {
            device
                .raw
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw))
        };
        Ok(Self {
            raw,
            size,
            address,
            heap: Some(heap.clone()),
            offset,
            device: device.clone(),
        })
    }

    /// `CreateCommittedResource` of a buffer: one with a heap of its own.
    pub fn committed(device: &Arc<Device>, kind: HeapKind, size: u64) -> Result<Self> {
        // (the size a buffer of `size` takes, which may be more)
        let probe = device.shared_buffer(
            vk::BufferCreateInfo::default()
                .size(size)
                .usage(buffer_usage(device)),
        );
        let info = vk::DeviceBufferMemoryRequirements::default().create_info(&probe);
        let mut req = vk::MemoryRequirements2::default();
        unsafe {
            device
                .raw
                .get_device_buffer_memory_requirements(&info, &mut req)
        };
        let heap = Heap::new(device, kind, req.memory_requirements.size)?;
        Self::placed(&heap, 0, size)
    }

    /// The CPU's view of the buffer's bytes, in a heap the CPU sees.
    ///
    /// # Safety
    ///
    /// No other view of these bytes may be alive while the slice is, and no queue may write
    /// them (nor read them, while the slice is written) until the slice is gone.
    #[allow(
        clippy::mut_from_ref,
        reason = "mapped memory, which the caller vouches for"
    )]
    pub unsafe fn mapped(&self) -> Option<&mut [u8]> {
        let p = self.heap.as_ref()?.mapped()?;
        Some(unsafe {
            std::slice::from_raw_parts_mut(p.add(self.offset as usize), self.size as usize)
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // (a user data set read it: not found for the next buffer given its handle)
        self.device.ring_gone(self.raw);
        unsafe { self.device.raw.destroy_buffer(self.raw, None) };
    }
}

/// An image's shape, as a D3D12 resource description gives it.
#[derive(Debug, Clone, Copy)]
pub struct ImageDesc {
    pub dim: vk::ImageType,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D image, else array layers.
    pub depth_or_layers: u32,
    pub mips: u32,
    pub samples: vk::SampleCountFlags,
    /// `ALLOW_RENDER_TARGET`.
    pub render_target: bool,
    /// `ALLOW_DEPTH_STENCIL`.
    pub depth_stencil: bool,
    /// `ALLOW_UNORDERED_ACCESS`.
    pub unordered_access: bool,
    /// Not `DENY_SHADER_RESOURCE`.
    pub shader_resource: bool,
}

impl ImageDesc {
    /// Whether the image may be viewed as cubes: square 2D layers, six or more of them, not
    /// multisampled (what Vulkan asks of a cube-compatible image).
    pub fn cube_compatible(&self) -> bool {
        self.dim == vk::ImageType::TYPE_2D
            && self.width == self.height
            && self.depth_or_layers >= 6
            && self.depth_or_layers.is_multiple_of(6)
            && self.samples == vk::SampleCountFlags::TYPE_1
    }

    /// The image's creation info (its usage and flags are what vendor SDKs ask of a tagged
    /// image: Streamline).
    pub fn info(&self) -> vk::ImageCreateInfo<'static> {
        use vk::ImageUsageFlags as U;
        let mut usage = U::TRANSFER_SRC | U::TRANSFER_DST;
        if self.shader_resource {
            usage |= U::SAMPLED;
        }
        if self.render_target {
            usage |= U::COLOR_ATTACHMENT;
        }
        if self.depth_stencil {
            usage |= U::DEPTH_STENCIL_ATTACHMENT;
        }
        if self.unordered_access {
            usage |= U::STORAGE;
        }
        let three = self.dim == vk::ImageType::TYPE_3D;
        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        if self.cube_compatible() {
            // a D3D12 2D array may be viewed as cubes
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if three && self.render_target {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(self.dim)
            .format(self.format)
            .extent(vk::Extent3D {
                width: self.width,
                height: self.height.max(1),
                depth: if three { self.depth_or_layers } else { 1 },
            })
            .mip_levels(self.mips.max(1))
            .array_layers(if three {
                1
            } else {
                self.depth_or_layers.max(1)
            })
            .samples(self.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED)
    }
}

/// What lists and views need of a texture: one of [`Image`]'s, or a swap chain's back buffer.
pub trait Texture {
    fn image(&self) -> vk::Image;
    fn desc(&self) -> &ImageDesc;
    fn device(&self) -> &Arc<Device>;
    /// The aspects of its format.
    fn aspects(&self) -> vk::ImageAspectFlags {
        crate::list::aspects(self.desc().format)
    }
}

impl Texture for Image {
    fn image(&self) -> vk::Image {
        self.raw
    }
    fn desc(&self) -> &ImageDesc {
        &self.desc
    }
    fn device(&self) -> &Arc<Device> {
        &self.heap.device
    }
}

pub struct Image {
    pub raw: vk::Image,
    pub desc: ImageDesc,
    pub heap: Arc<Heap>,
    pub offset: u64,
}

impl Image {
    /// `CreatePlacedResource` of a texture.
    pub fn placed(heap: &Arc<Heap>, offset: u64, desc: ImageDesc) -> Result<Self> {
        let device = &heap.device;
        if heap.imported {
            // (as D3D12 places only buffers in a heap opened from the process's memory)
            return Err(Error::Other(
                "an image cannot be placed in the process's own memory".into(),
            ));
        }
        let raw = unsafe {
            device
                .raw
                .create_image(&device.shared_image(desc.info()), None)
        }
        .map_err(vk_err("vkCreateImage"))?;
        let req = unsafe { device.raw.get_image_memory_requirements(raw) };
        crate::addresses::describe(vk::Handle::as_raw(raw), || {
            format!(
                "{:?} {:?} {}x{}x{}, {} mips, {} bytes at {offset:#x} of a heap of {} bytes",
                desc.dim,
                desc.format,
                desc.width,
                desc.height,
                desc.depth_or_layers,
                desc.mips,
                req.size,
                heap.size
            )
        });
        let bound = heap.check(&req, offset, "an image").and_then(|()| {
            unsafe { device.raw.bind_image_memory(raw, heap.raw, offset) }
                .map_err(vk_err("vkBindImageMemory"))
        });
        if let Err(e) = bound {
            unsafe { device.raw.destroy_image(raw, None) };
            return Err(e);
        }
        Ok(Self {
            raw,
            desc,
            heap: heap.clone(),
            offset,
        })
    }

    /// `GetResourceAllocationInfo`: the bytes and alignment a texture takes in a heap.
    pub fn allocation(device: &Device, desc: &ImageDesc) -> (u64, u64) {
        let info = device.shared_image(desc.info());
        let info = vk::DeviceImageMemoryRequirements::default().create_info(&info);
        let mut req = vk::MemoryRequirements2::default();
        unsafe {
            device
                .raw
                .get_device_image_memory_requirements(&info, &mut req)
        };
        (
            req.memory_requirements.size,
            req.memory_requirements.alignment,
        )
    }

    /// `CreateCommittedResource` of a texture.
    pub fn committed(device: &Arc<Device>, desc: ImageDesc) -> Result<Self> {
        let (size, _) = Self::allocation(device, &desc);
        let heap = Heap::new(device, HeapKind::Default, size)?;
        Self::placed(&heap, 0, desc)
    }

    /// The aspects of the image's format.
    pub fn aspects(&self) -> vk::ImageAspectFlags {
        crate::list::aspects(self.desc.format)
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        unsafe { self.heap.device.raw.destroy_image(self.raw, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::MemoryPropertyFlags as F;

    fn types(flags: &[F]) -> Vec<vk::MemoryType> {
        flags
            .iter()
            .map(|&property_flags| vk::MemoryType {
                property_flags,
                heap_index: 0,
            })
            .collect()
    }

    const HV: F = F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw());
    const CACHED: F = F::from_raw(HV.as_raw() | F::HOST_CACHED.as_raw());
    const BAR: F = F::from_raw(HV.as_raw() | F::DEVICE_LOCAL.as_raw());

    #[test]
    fn nvidia_heaps_take_the_systems_memory_where_images_cannot_go() {
        // An RTX card on Windows: optimal images in card memory alone.
        let t = types(&[F::empty(), F::DEVICE_LOCAL, HV, CACHED, BAR]);
        let (buffers, images) = (0b11111, 0b00011);
        let pick = |kind| choose(&t, buffers, images, kind);
        assert_eq!(pick(HeapKind::Default), Some(1));
        assert_eq!(pick(HeapKind::Upload), Some(2));
        assert_eq!(pick(HeapKind::Readback), Some(3));
        assert_eq!(pick(HeapKind::CardUpload), Some(4));
        // Without resizable BAR, card uploads go to the system's memory.
        let t = types(&[F::empty(), F::DEVICE_LOCAL, HV, CACHED]);
        assert_eq!(choose(&t, 0b1111, 0b0011, HeapKind::CardUpload), Some(2));
    }

    #[test]
    fn shared_memory_devices_keep_uploads_out_of_the_cards_part() {
        // An APU: the carve-out the CPU maps is listed among the visible types.
        let t = types(&[F::DEVICE_LOCAL, BAR, HV, CACHED]);
        let (buffers, images) = (0b1111, 0b1111);
        assert_eq!(choose(&t, buffers, images, HeapKind::Upload), Some(2));
        assert_eq!(choose(&t, buffers, images, HeapKind::Readback), Some(3));
        assert_eq!(choose(&t, buffers, images, HeapKind::CardUpload), Some(1));
        // A software device: one type for everything.
        let one = F::from_raw(BAR.as_raw() | F::HOST_CACHED.as_raw());
        let t = types(&[one]);
        for kind in [
            HeapKind::Default,
            HeapKind::Upload,
            HeapKind::Readback,
            HeapKind::CardUpload,
        ] {
            assert_eq!(choose(&t, 1, 1, kind), Some(0), "{kind:?}");
        }
    }
}
