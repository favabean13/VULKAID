//! Command queues and fences: `larp-vk`'s lanes and timeline fences ([`larp_vk::Lane`], whose
//! module says how D3D12's queue order is kept).

#![allow(non_snake_case)]

use std::sync::Arc;

use larp_vk::QueueKind;

use crate::com::*;
use crate::device::Device;
use crate::own::*;
use crate::types::*;

pub struct Fence {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub vk: Arc<larp_vk::Fence>,
}

impl HasCommon for Fence {
    fn common(&self) -> &Common {
        &self.common
    }
}

pub struct Queue {
    common: Common,
    pub(crate) device: Arc<Device>,
    desc: D3D12_COMMAND_QUEUE_DESC,
    pub lane: Arc<larp_vk::Lane>,
}

impl HasCommon for Queue {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl ID3D12Device {
    pub unsafe fn CreateCommandQueue<T: Interface>(
        &self,
        pdesc: *const D3D12_COMMAND_QUEUE_DESC,
    ) -> Result<T> {
        // SAFETY: the caller's description.
        let desc = *unsafe { pdesc.as_ref() }.ok_or_else(|| invalid("no description"))?;
        let kind = match desc.Type.0 {
            0 => QueueKind::Graphics,
            2 => QueueKind::Compute,
            3 => QueueKind::Transfer,
            t => return Err(invalid(format!("queue type {t}"))),
        };
        let lane = self.0.lanes.lane(kind).map_err(vk)?;
        ID3D12CommandQueue(
            Arc::new(Queue {
                common: Common::default(),
                device: self.0.arc(),
                desc,
                lane,
            })
            .into(),
        )
        .cast()
    }

    /// Not D3D12's: a queue of graphics `lane` (one of the layer's), for the swap chain.
    pub fn queue_of(&self, lane: Arc<larp_vk::Lane>) -> ID3D12CommandQueue {
        ID3D12CommandQueue(
            Arc::new(Queue {
                common: Common::default(),
                device: self.0.arc(),
                desc: D3D12_COMMAND_QUEUE_DESC::default(),
                lane,
            })
            .into(),
        )
    }

    pub unsafe fn CreateFence<T: Interface>(
        &self,
        initial: u64,
        _flags: D3D12_FENCE_FLAGS,
    ) -> Result<T> {
        self.0.alive()?;
        let vk = Arc::new(self.0.check(larp_vk::Fence::new(&self.0.vk, initial))?);
        ID3D12Fence(
            Arc::new(Fence {
                common: Common::default(),
                device: self.0.arc(),
                vk,
            })
            .into(),
        )
        .cast()
    }
}

impl ID3D12CommandQueue {
    pub unsafe fn ExecuteCommandLists(&self, lists: &[Option<ID3D12CommandList>]) {
        let mut buffers = Vec::with_capacity(lists.len());
        for l in lists.iter().flatten() {
            let rec = l.0.rec.lock().unwrap_or_else(|e| e.into_inner());
            match (&rec.vk, rec.open) {
                (Some(v), false) => buffers.push(v.raw),
                _ => tracing::warn!("ExecuteCommandLists of a list not closed: left out"),
            }
        }
        self.0.lane.execute(&buffers);
    }

    pub unsafe fn Signal<P0: Param<ID3D12Fence>>(&self, fence: P0, value: u64) -> Result<()> {
        let f = fence.param().ok_or_else(|| invalid("no fence"))?;
        self.0.lane.signal(&f.0.vk, value).map_err(vk)
    }

    pub unsafe fn Wait<P0: Param<ID3D12Fence>>(&self, fence: P0, value: u64) -> Result<()> {
        let f = fence.param().ok_or_else(|| invalid("no fence"))?;
        self.0.lane.wait(&f.0.vk, value);
        Ok(())
    }

    pub unsafe fn GetDesc(&self) -> D3D12_COMMAND_QUEUE_DESC {
        self.0.desc
    }

    pub unsafe fn GetTimestampFrequency(&self) -> Result<u64> {
        Ok(self.0.device.vk.timestamp_frequency())
    }

    /// The card's timestamp clock and `QueryPerformanceCounter` read together (Vulkan's
    /// calibrated timestamps); fails where the device has none.
    pub unsafe fn GetClockCalibration(&self, gpu: *mut u64, cpu: *mut u64) -> Result<()> {
        let (card, ours) = self
            .0
            .device
            .vk
            .clock_calibration()
            .ok_or_else(|| fail("no calibrated timestamps"))?;
        // SAFETY: the caller's places.
        unsafe {
            gpu.write(card);
            cpu.write(ours);
        }
        Ok(())
    }

    pub unsafe fn SetMarker(
        &self,
        _metadata: u32,
        _data: Option<*const std::ffi::c_void>,
        _size: u32,
    ) {
    }

    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }

    /// Not D3D12's: the lane it submits on.
    pub fn lane(&self) -> &Arc<larp_vk::Lane> {
        &self.0.lane
    }

    /// `UpdateTileMappings` of a reserved buffer.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn UpdateTileMappings<P0: Param<ID3D12Resource>, P4: Param<ID3D12Heap>>(
        &self,
        resource: P0,
        region_count: u32,
        starts: Option<*const D3D12_TILED_RESOURCE_COORDINATE>,
        sizes: Option<*const D3D12_TILE_REGION_SIZE>,
        heap: P4,
        range_count: u32,
        range_flags: Option<*const D3D12_TILE_RANGE_FLAGS>,
        heap_starts: Option<*const u32>,
        range_tiles: Option<*const u32>,
        _flags: D3D12_TILE_MAPPING_FLAGS,
    ) {
        let r = (|| -> Result<()> {
            let res = resource.param().ok_or_else(|| invalid("no resource"))?;
            let buffer = res
                .0
                .buffer()
                .ok_or_else(|| invalid("tile mappings of a texture"))?;
            let whole = (buffer.size.div_ceil(larp_vk::TILE)) as u32;
            // SAFETY: the caller's arrays of the counts given.
            let at = |p: Option<*const u32>, i: usize| {
                p.filter(|p| !p.is_null()).map(|p| unsafe { *p.add(i) })
            };
            // The regions' tiles, in order.
            let regions: Vec<(u32, u32)> = (0..region_count.max(1) as usize)
                .map(|i| {
                    // SAFETY: as above.
                    let start = starts
                        .filter(|p| !p.is_null())
                        .map_or(0, |p| unsafe { (*p.add(i)).X });
                    // SAFETY: as above.
                    let n = sizes
                        .filter(|p| !p.is_null())
                        .map_or(whole - start, |p| unsafe { (*p.add(i)).NumTiles });
                    (start, n)
                })
                .collect();
            // The ranges' tiles: (flags, heap tile, count).
            let ranges: Vec<(i32, u32, u32)> = (0..range_count as usize)
                .map(|i| {
                    // SAFETY: as above.
                    let flags = range_flags
                        .filter(|p| !p.is_null())
                        .map_or(0, |p| unsafe { (*p.add(i)).0 });
                    (
                        flags,
                        at(heap_starts, i).unwrap_or(0),
                        at(range_tiles, i).unwrap_or(u32::MAX),
                    )
                })
                .collect();
            let heap = heap.param().map(|h| h.0.vk.clone());
            let mut runs = Vec::new();
            let (mut ri, mut used_in_range) = (0usize, 0u32);
            for (start, count) in regions {
                let mut done = 0;
                while done < count {
                    let Some(&(flags, heap_tile, tiles)) = ranges.get(ri) else {
                        break;
                    };
                    let n = (count - done).min(tiles - used_in_range);
                    let memory = match flags {
                        1 => None,
                        2 => {
                            done += n;
                            used_in_range += n;
                            if used_in_range == tiles {
                                ri += 1;
                                used_in_range = 0;
                            }
                            continue;
                        }
                        4 => heap.as_ref().map(|h| (h.clone(), heap_tile)),
                        _ => heap
                            .as_ref()
                            .map(|h| (h.clone(), heap_tile + used_in_range)),
                    };
                    if flags == 4 {
                        // (one heap tile for every tile of the run)
                        for k in 0..n {
                            runs.push((start + done + k, 1, memory.clone()));
                        }
                    } else {
                        runs.push((start + done, n, memory));
                    }
                    done += n;
                    used_in_range += n;
                    if used_in_range == tiles {
                        ri += 1;
                        used_in_range = 0;
                    }
                }
            }
            let ranges: Vec<larp_vk::TileRange<'_>> = runs
                .iter()
                .map(|(tile, tiles, m)| larp_vk::TileRange {
                    tile: *tile,
                    tiles: *tiles,
                    memory: m.as_ref().map(|(h, t)| (&**h, *t)),
                })
                .collect();
            self.0.lane.map_tiles(buffer, &ranges).map_err(vk)
        })();
        if let Err(e) = r {
            tracing::warn!(error = %e, "UpdateTileMappings: left out");
        }
    }
}

impl ID3D12Fence {
    pub unsafe fn GetCompletedValue(&self) -> u64 {
        self.0.device.lanes.completed(&self.0.vk)
    }

    pub unsafe fn Signal(&self, value: u64) -> Result<()> {
        self.0.device.check(self.0.vk.signal(value))
    }

    /// Sets `event` once the fence reaches `value`; with no event, waits for it.
    pub unsafe fn SetEventOnCompletion(&self, value: u64, event: HANDLE) -> Result<()> {
        let lanes = &self.0.device.lanes;
        if event.0.is_null() {
            return lanes.wait(&self.0.vk, value).map_err(vk);
        }
        lanes.on_reached(&self.0.vk, value, set_event, event.0 as usize);
        Ok(())
    }

    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }

    /// Not D3D12's: its timeline.
    pub fn native(&self) -> &Arc<larp_vk::Fence> {
        &self.0.vk
    }
}

/// Sets a Win32 event by its handle.
pub fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the caller's event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as _);
    }
    #[cfg(not(windows))]
    let _ = event;
}
