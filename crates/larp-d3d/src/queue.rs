//! Command queues and fences.
//!
//! A queue's `Wait` holds back what is submitted after it, which a Vulkan semaphore wait in a
//! batch of its own would not (later batches start without it), so waits are kept and carried
//! by the queue's next batch. Every batch also signals the queue's own timeline, which the swap
//! chain waits for before it presents, and waits for the batch before it: D3D12 runs a queue's
//! `ExecuteCommandLists` one after another, their writes visible to the next (resources decay to
//! `COMMON` between them), where Vulkan's batches on a queue may overlap.
//!
//! Textures start in no layout: the first submission after one is made changes them to
//! `GENERAL` first ([`crate::resource::Inits`]), in a batch of its own that waits only for the
//! init batch before it and signals the device's init fence, which batches on other queues wait
//! for once.

#![allow(non_snake_case)]

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use larp_vk::{QueueKind, vk};

use crate::com::*;
use crate::device::Device;
use crate::own::*;
use crate::types::*;

pub struct Fence {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) vk: larp_vk::Fence,
}

impl HasCommon for Fence {
    fn common(&self) -> &Common {
        &self.common
    }
}

struct QState {
    /// The queue's timeline: the value its last batch signals.
    value: u64,
    /// `Wait`s the next batch carries.
    waits: Vec<(ID3D12Fence, u64)>,
    /// The `Wait`s the last batch carried, said when a fence event waits long ([`long_wait`]).
    last_waits: Vec<(ID3D12Fence, u64)>,
    /// The device's init value this queue's batches have waited for.
    init_seen: u64,
    /// Lists that changed textures' layouts, and the timeline value their batch signals.
    init_lists: Vec<(larp_vk::List, u64)>,
}

pub struct Queue {
    common: Common,
    pub(crate) device: Arc<Device>,
    desc: D3D12_COMMAND_QUEUE_DESC,
    pub(crate) kind: QueueKind,
    pub vk: larp_vk::Queue,
    /// The queue's own timeline.
    pub timeline: larp_vk::Fence,
    state: Mutex<QState>,
}

impl HasCommon for Queue {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl Queue {
    /// The timeline value of the last batch sent.
    pub(crate) fn sent(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).value
    }

    /// Submits `lists` with the queue's waits, its textures' first layouts and its timeline:
    /// the timeline value the batch signals.
    pub fn submit(
        &self,
        lists: &[vk::CommandBuffer],
        signals: &[(&larp_vk::Fence, u64)],
    ) -> Result<u64> {
        let device = &self.device;
        device.alive()?;
        device.retire();
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // Textures made since a batch last did: changed to their first layout by a batch of
        // their own, before the lists. It waits for nothing but the init batch before it (on
        // whichever queue), so the init fence's value only rises (a timeline set back is
        // undefined) and always comes: carried with the title's `Wait`s, a batch on another
        // queue that waits for it would wait for those too, and a queue whose later batch
        // signals what they wait for would wait for itself (a stall with no list running).
        let pending = device.vk.take_new_textures();
        let mut init_signal = None;
        if !pending.is_empty() {
            let done = device.check(self.timeline.completed())?;
            let reuse = s.init_lists.iter().position(|(_, v)| *v <= done);
            let mut l = match reuse {
                Some(i) => s.init_lists.swap_remove(i).0,
                None => device.check(larp_vk::List::new(&device.vk, self.kind))?,
            };
            device.check(l.begin())?;
            let barriers: Vec<_> = pending
                .iter()
                .filter_map(|r| r.texture())
                .map(|t| larp_vk::Barrier::Image {
                    image: t,
                    before: larp_vk::State::Undefined,
                    after: larp_vk::State::Common,
                    mips: None,
                    layers: None,
                })
                .collect();
            l.barrier(&barriers);
            device.check(l.end())?;
            // (under the lock through the submission: init batches are submitted in the order
            // of their values)
            let mut v = device.init_value.lock().unwrap_or_else(|e| e.into_inner());
            let value = *v + 1;
            let before = [(&device.init_fence, value - 1)];
            let r = self.vk.submit(
                &device.vk,
                &[l.raw],
                if value > 1 { &before } else { &[] },
                &[(&device.init_fence, value)],
            );
            // (the list is reused once the queue's next batch, which waits for it, has run)
            let next = s.value + 1;
            s.init_lists.push((l, next));
            device.check(r)?;
            *v = value;
            init_signal = Some(value);
        }
        let init_now = match init_signal {
            Some(v) => v,
            None => *device.init_value.lock().unwrap_or_else(|e| e.into_inner()),
        };
        let mut waits: Vec<(&larp_vk::Fence, u64)> = Vec::with_capacity(s.waits.len() + 2);
        waits.extend(s.waits.iter().map(|(f, v)| (&f.0.vk, *v)));
        if s.value > 0 {
            waits.push((&self.timeline, s.value));
        }
        if init_now > s.init_seen {
            waits.push((&device.init_fence, init_now));
        }
        let value = s.value + 1;
        let mut all_signals: Vec<(&larp_vk::Fence, u64)> = Vec::with_capacity(signals.len() + 1);
        all_signals.extend_from_slice(signals);
        all_signals.push((&self.timeline, value));
        let r = self.vk.submit(&device.vk, lists, &waits, &all_signals);
        drop(waits);
        device.check(r)?;
        let s = &mut *s;
        std::mem::swap(&mut s.waits, &mut s.last_waits);
        s.waits.clear();
        s.value = value;
        s.init_seen = init_now;
        Ok(value)
    }

    /// The value of the queue's last batch, once what its next would carry (`Wait`s, textures'
    /// first layouts) is submitted: what a present waits for.
    pub(crate) fn flushed(&self) -> Result<u64> {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.waits.is_empty() && !self.device.vk.has_new_textures() {
            return Ok(s.value);
        }
        drop(s);
        self.submit(&[], &[])
    }
}

/// The Vulkan queue for a new D3D12 queue of `kind`: one no live D3D12 queue has (the kind's
/// first, then its spare queues). D3D12's queues run apart: one may wait at a fence another
/// signals only later, which on one Vulkan queue stops both for good (the queue stands at the
/// wait, and what would signal it is behind it). Only where the family has no queue left do two
/// share one, said once.
fn own_queue(
    device: &larp_vk::Device,
    kind: QueueKind,
    made: &[std::sync::Weak<Queue>],
) -> larp_vk::Queue {
    let taken: Vec<vk::Queue> = made
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter(|q| q.kind == kind)
        .map(|q| q.vk.raw)
        .collect();
    let first = device.queue(kind);
    if let Some(q) = std::iter::once(first)
        .chain(device.spare(kind))
        .find(|q| !taken.contains(&q.raw))
    {
        return q.clone();
    }
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(
            ?kind,
            queues = taken.len() + 1,
            "D3D12 queues of one kind share a Vulkan queue (the family has no more): a wait \
             for a fence another of them signals later stops them both (said once)"
        );
    }
    first.clone()
}

impl ID3D12Device {
    pub unsafe fn CreateCommandQueue<T: Interface>(
        &self,
        pdesc: *const D3D12_COMMAND_QUEUE_DESC,
    ) -> Result<T> {
        self.0.alive()?;
        // SAFETY: the caller's description.
        let desc = *unsafe { pdesc.as_ref() }.ok_or_else(|| invalid("no description"))?;
        let kind = match desc.Type.0 {
            0 => QueueKind::Graphics,
            2 => QueueKind::Compute,
            3 => QueueKind::Transfer,
            t => return Err(invalid(format!("queue type {t}"))),
        };
        let timeline = self.0.check(larp_vk::Fence::new(&self.0.vk, 0))?;
        // The kind's queues made, under their lock until this one is among them.
        let mut queues = self.0.queues.lock().unwrap_or_else(|e| e.into_inner());
        let vk = own_queue(&self.0.vk, kind, &queues);
        let queue = Arc::new(Queue {
            common: Common::default(),
            device: self.0.arc(),
            desc,
            kind,
            vk,
            timeline,
            state: Mutex::new(QState {
                value: 0,
                waits: Vec::new(),
                last_waits: Vec::new(),
                init_seen: 0,
                init_lists: Vec::new(),
            }),
        });
        queues.retain(|q| q.strong_count() > 0);
        queues.push(Arc::downgrade(&queue));
        drop(queues);
        ID3D12CommandQueue(queue.into()).cast()
    }

    pub unsafe fn CreateFence<T: Interface>(
        &self,
        initial: u64,
        _flags: D3D12_FENCE_FLAGS,
    ) -> Result<T> {
        self.0.alive()?;
        let vk = self.0.check(larp_vk::Fence::new(&self.0.vk, initial))?;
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
        self.execute(&buffers);
    }

    /// Submits closed Vulkan lists, in order, after the queue's pending waits.
    pub fn execute(&self, buffers: &[vk::CommandBuffer]) {
        if let Err(e) = self.0.submit(buffers, &[]) {
            tracing::error!(error = %e, "ExecuteCommandLists: not submitted");
        }
    }

    pub unsafe fn Signal<P0: Param<ID3D12Fence>>(&self, fence: P0, value: u64) -> Result<()> {
        let f = fence.param().ok_or_else(|| invalid("no fence"))?;
        self.0.submit(&[], &[(&f.0.vk, value)]).map(|_| ())
    }

    pub unsafe fn Wait<P0: Param<ID3D12Fence>>(&self, fence: P0, value: u64) -> Result<()> {
        let f = fence.param().ok_or_else(|| invalid("no fence"))?;
        self.0
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .waits
            .push((f.clone(), value));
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

    /// Not D3D12's: `UpdateTileMappings` of reserved `buffer` in `larp-vk`'s terms, after the
    /// queue's work so far and the waits queued on it.
    pub fn map_tiles(
        &self,
        buffer: &larp_vk::Buffer,
        ranges: &[larp_vk::TileRange<'_>],
    ) -> Result<()> {
        let q = &self.0;
        let mut s = q.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waits: Vec<(&larp_vk::Fence, u64)> =
            s.waits.iter().map(|(f, v)| (&f.0.vk, *v)).collect();
        if s.value > 0 {
            waits.push((&q.timeline, s.value));
        }
        let value = s.value + 1;
        let r = q.vk.map_tiles(
            &q.device.vk,
            buffer,
            ranges,
            &waits,
            &[(&q.timeline, value)],
        );
        drop(waits);
        q.device.check(r)?;
        let s = &mut *s;
        std::mem::swap(&mut s.waits, &mut s.last_waits);
        s.waits.clear();
        s.value = value;
        Ok(())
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
            self.map_tiles(buffer, &ranges)
        })();
        if let Err(e) = r {
            tracing::warn!(error = %e, "UpdateTileMappings: left out");
        }
    }
}

impl ID3D12Fence {
    pub unsafe fn GetCompletedValue(&self) -> u64 {
        if self.0.device.alive().is_err() {
            return u64::MAX;
        }
        // (a lost device found here removes D3D12's, as DXGI says at its next call)
        self.0
            .device
            .check(self.0.vk.completed())
            .unwrap_or(u64::MAX)
    }

    pub unsafe fn Signal(&self, value: u64) -> Result<()> {
        self.0.device.check(self.0.vk.signal(value))?;
        self.0.device.waiter.poke();
        Ok(())
    }

    /// Sets `event` once the fence reaches `value`; with no event, waits for it.
    pub unsafe fn SetEventOnCompletion(&self, value: u64, event: HANDLE) -> Result<()> {
        if event.0.is_null() {
            loop {
                self.0.device.alive()?;
                if self
                    .0
                    .device
                    .check(self.0.vk.wait(value, Some(Duration::from_millis(500))))?
                {
                    return Ok(());
                }
            }
        }
        if self.0.vk.completed().is_ok_and(|v| v >= value) {
            set_event(event);
            return Ok(());
        }
        self.0.device.waiter.add(self.clone(), value, event);
        Ok(())
    }

    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }
}

fn set_event(event: HANDLE) {
    #[cfg(windows)]
    // SAFETY: the caller's event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event.0);
    }
    #[cfg(not(windows))]
    let _ = event;
}

/// Events waiting for fences: one thread a device sets them, started at the first.
#[derive(Default)]
pub(crate) struct Waiter {
    pending: Arc<(Mutex<WaitList>, Condvar)>,
}

#[derive(Default)]
struct WaitList {
    /// Each fence, the value its event waits for, the event, and when it was added.
    entries: Vec<(ID3D12Fence, u64, usize, Instant)>,
    started: bool,
    /// Bumped to make the thread look again.
    poked: u64,
    /// A timeline the thread waits for beside the fences, signalled to `poked` when an entry
    /// is added: the thread looks at it at once, not when its wait for the others ends.
    bell: Option<Arc<larp_vk::Fence>>,
}

impl Waiter {
    fn add(&self, fence: ID3D12Fence, value: u64, event: HANDLE) {
        let (lock, cv) = &*self.pending;
        let mut w = lock.lock().unwrap_or_else(|e| e.into_inner());
        if w.bell.is_none() {
            w.bell = larp_vk::Fence::new(&fence.0.device.vk, 0)
                .ok()
                .map(Arc::new);
        }
        w.entries
            .push((fence, value, event.0 as usize, Instant::now()));
        w.poked += 1;
        if let Some(bell) = &w.bell {
            let _ = bell.signal(w.poked);
        }
        if !w.started {
            w.started = true;
            let pending = self.pending.clone();
            let spawned = std::thread::Builder::new()
                .name("larp-d3d fences".into())
                .spawn(move || run(pending));
            if let Err(e) = spawned {
                tracing::error!(error = %e, "fence events: no thread");
                w.started = false;
            }
        }
        cv.notify_one();
    }

    /// Lets the bell go (with it, the thread's hold on the Vulkan device): the device is going.
    pub(crate) fn close(&self) {
        let mut w = self.pending.0.lock().unwrap_or_else(|e| e.into_inner());
        w.bell = None;
    }

    fn poke(&self) {
        let (lock, cv) = &*self.pending;
        let mut w = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !w.entries.is_empty() {
            w.poked += 1;
            cv.notify_one();
        }
    }
}

/// An event not set after this long is said, with what the GPU was running then.
const LONG_WAIT: Duration = Duration::from_secs(10);

/// The waiter thread: waits for any pending fence or the bell (a new entry), up to a few
/// milliseconds at a time, and sets the events of those reached. A lost device sets every
/// event (D3D12's fences then read `u64::MAX`) and removes D3D12's device, which says what
/// the GPU was running: a wait for a lost device would otherwise never end, and the title
/// would stop with nothing in the log.
fn run(pending: Arc<(Mutex<WaitList>, Condvar)>) {
    let (lock, cv) = &*pending;
    let mut semaphores = Vec::new();
    let mut values = Vec::new();
    // The longest-waiting entry said last (its fence's semaphore and value), said once.
    let mut said: Option<(vk::Semaphore, u64)> = None;
    loop {
        let (batch, bell, long): (Vec<(ID3D12Fence, u64)>, _, _) = {
            let mut w = lock.lock().unwrap_or_else(|e| e.into_inner());
            while w.entries.is_empty() {
                w = cv.wait(w).unwrap_or_else(|e| e.into_inner());
            }
            // Set what is reached (all of it on a lost device, and on a fence that cannot
            // be read, as D3D12's `GetCompletedValue` of `u64::MAX`).
            w.entries.retain(|(f, v, e, _)| {
                let device = &f.0.device;
                let reached = device.alive().is_err()
                    || device.check(f.0.vk.completed()).map_or(true, |c| c >= *v);
                if reached {
                    set_event(HANDLE(*e as *mut _));
                }
                !reached
            });
            let long = w
                .entries
                .iter()
                .filter(|(.., at)| at.elapsed() >= LONG_WAIT)
                .min_by_key(|(.., at)| *at)
                .map(|(f, v, _, at)| (f.clone(), *v, at.elapsed()));
            let batch = w.entries.iter().map(|(f, v, ..)| (f.clone(), *v)).collect();
            (batch, w.bell.clone().map(|b| (b, w.poked + 1)), long)
        };
        if batch.is_empty() {
            continue;
        }
        if let Some((f, v, waited)) = long
            && said != Some((f.0.vk.raw, v))
        {
            said = Some((f.0.vk.raw, v));
            long_wait(&f, v, waited);
        }
        let device = &batch[0].0.0.device;
        semaphores.clear();
        values.clear();
        semaphores.extend(batch.iter().map(|(f, _)| f.0.vk.raw));
        values.extend(batch.iter().map(|(_, v)| *v));
        if let Some((bell, next)) = &bell {
            semaphores.push(bell.raw);
            values.push(*next);
        }
        let info = vk::SemaphoreWaitInfo::default()
            .flags(vk::SemaphoreWaitFlags::ANY)
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the device's semaphores, alive while their fences are held.
        let waited = unsafe { device.vk.raw.wait_semaphores(&info, 4_000_000) };
        if waited == Err(vk::Result::ERROR_DEVICE_LOST) {
            // (removes D3D12's device; the next look sets every event)
            let _ = device.check::<()>(Err(larp_vk::Error::Vk {
                what: "vkWaitSemaphores",
                result: vk::Result::ERROR_DEVICE_LOST,
            }));
        }
    }
}

/// Each queue's last batch, what it has run, and the waits its last batch carried with the
/// values their fences have: the one waiting on a value not reached is the one held.
fn queues_said(device: &Device) {
    let queues = device
        .queues
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    for (i, q) in queues
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .enumerate()
    {
        let s = q.state.lock().unwrap_or_else(|e| e.into_inner());
        let waits: Vec<String> = s
            .last_waits
            .iter()
            .map(|(f, v)| {
                let at =
                    f.0.vk
                        .completed()
                        .map_or_else(|e| e.to_string(), |c| c.to_string());
                format!("fence {:p} to {v} (at {at})", Shared::as_ptr(&f.0))
            })
            .collect();
        tracing::warn!(
            queue = i,
            kind = ?q.kind,
            sent = s.value,
            ran = ?q.timeline.completed(),
            init_seen = s.init_seen,
            init_at = ?device.init_fence.completed(),
            waits = ?waits,
            "fence event: a queue's last batch"
        );
    }
}

/// An event `waited` for fence `f` to reach `value`, not set: the fence's value, and with
/// breadcrumbs on the lists the GPU had begun and not ended (a list that never ends, or a
/// queue held by a wait that nothing signals, which leaves no list begun).
fn long_wait(f: &ID3D12Fence, value: u64, waited: Duration) {
    let vk = &f.0.device.vk;
    let at = f.0.vk.completed();
    tracing::warn!(
        value,
        fence = ?at,
        secs = waited.as_secs(),
        "fence event: not set yet: the fence has not reached the value the event waits for"
    );
    if !vk.caps.breadcrumbs {
        tracing::warn!(
            "fence event: breadcrumbs are off, so what the GPU runs is not known \
             (series-s-debug.cmd, or LARP_VK_BREADCRUMBS=1, turns them on)"
        );
        return;
    }
    let running = vk.lost_lists();
    if running.is_empty() {
        tracing::warn!(
            "fence event: no list is running: the queue waits for a fence nothing has signalled"
        );
        queues_said(&f.0.device);
    }
    for (i, b) in running.iter().enumerate() {
        tracing::warn!("fence event: list {i} running: {b}");
    }
}
