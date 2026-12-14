//! The layer's queues and fences: `larp-vk`'s lanes ([`larp_vk::Lane`], D3D12's queue order)
//! and timelines, with the device's lanes, which say whether it is lost.

use std::sync::Arc;

use crate::d3d12::HANDLE;
use larp_vk::{Lane, Lanes};
use windows::core::Result;

/// A host queue.
pub(crate) type Queue = Arc<Lane>;

/// A fence of the layer's: a timeline, read as D3D12 reads fences (`u64::MAX` once the device
/// is lost).
#[derive(Clone)]
pub(crate) struct Fence {
    pub(crate) vk: Arc<larp_vk::Fence>,
    lanes: Arc<Lanes>,
}

impl Fence {
    pub(crate) fn new(device: &crate::gpu::Device) -> Result<Fence> {
        let lanes = device.lanes().clone();
        let vk = Arc::new(device.check(larp_vk::Fence::new(device.vk(), 0))?);
        Ok(Fence { vk, lanes })
    }

    /// `GetCompletedValue`.
    pub(crate) fn value(&self) -> u64 {
        self.lanes.completed(&self.vk)
    }

    /// `SetEventOnCompletion`: `event` set once the fence reaches `value` (with no event, a wait
    /// for it here).
    pub(crate) fn set_event(&self, value: u64, event: HANDLE) -> Result<()> {
        if event.0.is_null() {
            return self.lanes.wait(&self.vk, value).map_err(crate::gpu::error);
        }
        self.lanes
            .on_reached(&self.vk, value, set_event, event.0 as usize);
        Ok(())
    }
}

/// Sets a Win32 event (`on_reached`'s callback).
fn set_event(event: usize) {
    // SAFETY: the caller's event handle.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(event as _) };
}

/// A lane of `kind` of `device`'s.
pub(crate) fn queue(device: &crate::gpu::Device, kind: larp_vk::QueueKind) -> Result<Queue> {
    device.lanes().lane(kind).map_err(crate::gpu::error)
}

/// `Signal`: `fence` set to `value` once what `queue` was sent so far has run.
pub(crate) fn signal(queue: &Queue, fence: &Fence, value: u64) -> Result<()> {
    queue.signal(&fence.vk, value).map_err(crate::gpu::error)
}

/// `Wait`: `queue`'s next batch waits for `fence` to reach `value`.
pub(crate) fn wait(queue: &Queue, fence: &Fence, value: u64) {
    queue.wait(&fence.vk, value);
}
