//! Reserved buffers (`CreateReservedResource`) and their tile mappings
//! (`ID3D12CommandQueue::UpdateTileMappings`): `larp-gpu`'s `sparse.rs` on Vulkan's sparse
//! buffers.
//!
//! A reserved buffer's addresses are its whole size from the start, with no memory behind them.
//! Memory is mapped into it in 64 KiB tiles, D3D12's: each run of tiles from a heap at a tile
//! offset, or mapped to nothing. A mapping is a queue operation (`vkQueueBindSparse`). Like
//! D3D12's, it is ordered against the queue's command lists by fences alone, so the lists that
//! use the tiles wait for its signal. Reads of a tile with no memory are undefined unless
//! [`Caps::sparse_strict`](crate::Caps) (D3D12's tier 2, where they read zeros).
//!
//! The heaps mapped in are the caller's to keep, as on D3D12, for as long as a mapping names
//! them and work may read them.

use std::sync::Arc;

use ash::vk;

use crate::device::{Device, Queue};
use crate::error::{Error, Result, vk_err};
use crate::fence::Fence;
use crate::memory::{Buffer, Heap, buffer_usage};

/// D3D12's tile: 64 KiB.
pub const TILE: u64 = 64 << 10;

/// A run of a reserved buffer's tiles and what is mapped to it ([`Queue::map_tiles`]).
#[derive(Clone, Copy)]
pub struct TileRange<'a> {
    /// The first tile of the buffer, and how many.
    pub tile: u32,
    pub tiles: u32,
    /// A heap and the tile of it the run starts at; `None`: mapped to nothing.
    pub memory: Option<(&'a Heap, u32)>,
}

impl Buffer {
    /// `CreateReservedResource` of a buffer of `size` bytes, no tile mapped
    /// ([`Caps::sparse_buffers`](crate::Caps)).
    pub fn reserved(device: &Arc<Device>, size: u64) -> Result<Self> {
        if !device.caps.sparse_buffers {
            return Err(Error::Other(
                "reserved buffers, on a device without sparse buffers".into(),
            ));
        }
        let info = device
            .shared_buffer(vk::BufferCreateInfo::default())
            .size(size.next_multiple_of(TILE))
            .usage(buffer_usage(device))
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        let raw =
            unsafe { device.raw.create_buffer(&info, None) }.map_err(vk_err("vkCreateBuffer"))?;
        let req = unsafe { device.raw.get_buffer_memory_requirements(raw) };
        if !TILE.is_multiple_of(req.alignment) {
            unsafe { device.raw.destroy_buffer(raw, None) };
            return Err(Error::Other(format!(
                "sparse buffers of blocks of {} bytes: 64 KiB tiles do not fit them",
                req.alignment
            )));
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
            heap: None,
            offset: 0,
            device: device.clone(),
        })
    }
}

impl Queue {
    /// `UpdateTileMappings` of a reserved buffer: each range's tiles mapped to its heap's
    /// tiles, or to nothing; once every `(fence, value)` of `waits` is reached, setting each of
    /// `signals` when done.
    pub fn map_tiles(
        &self,
        device: &Device,
        buffer: &Buffer,
        ranges: &[TileRange<'_>],
        waits: &[(&Fence, u64)],
        signals: &[(&Fence, u64)],
    ) -> Result<()> {
        if buffer.heap.is_some() {
            return Err(Error::Other(
                "tile mappings of a buffer that is not reserved".into(),
            ));
        }
        let req = unsafe { device.raw.get_buffer_memory_requirements(buffer.raw) };
        let mut binds = Vec::with_capacity(ranges.len());
        for r in ranges {
            let offset = u64::from(r.tile) * TILE;
            let size = (u64::from(r.tiles) * TILE).min(req.size.saturating_sub(offset));
            if r.tiles == 0 {
                continue;
            }
            if offset >= req.size || size == 0 {
                return Err(Error::Other(format!(
                    "tiles {}+{} of a reserved buffer of {} bytes",
                    r.tile, r.tiles, buffer.size
                )));
            }
            let (memory, memory_offset) = match r.memory {
                Some((heap, at)) => {
                    let at = u64::from(at) * TILE;
                    let need = vk::MemoryRequirements { size, ..req };
                    heap.check(&need, at, "tiles of a reserved buffer")?;
                    (heap.raw, at)
                }
                None => (vk::DeviceMemory::null(), 0),
            };
            binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(offset)
                    .size(size)
                    .memory(memory)
                    .memory_offset(memory_offset),
            );
        }
        let buffer_binds = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(buffer.raw)
            .binds(&binds)];
        let (wait_semaphores, wait_values): (Vec<_>, Vec<_>) =
            waits.iter().map(|(f, v)| (f.raw, *v)).unzip();
        let (signal_semaphores, signal_values): (Vec<_>, Vec<_>) =
            signals.iter().map(|(f, v)| (f.raw, *v)).unzip();
        let mut values = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        let mut info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_semaphores)
            .signal_semaphores(&signal_semaphores)
            .push_next(&mut values);
        if !binds.is_empty() {
            info = info.buffer_binds(&buffer_binds);
        }
        let _held = self.hold();
        unsafe {
            device
                .raw
                .queue_bind_sparse(self.raw, &[info], vk::Fence::null())
        }
        .map_err(vk_err("vkQueueBindSparse"))
    }
}
