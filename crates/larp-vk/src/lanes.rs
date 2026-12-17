//! D3D12's queues on Vulkan's ([`Lane`]): batches run in order, waits carried, textures' first
//! layouts set, a lost device told once, and events set when fences reach values ([`Lanes`]).
//!
//! A queue's `Wait` holds back what is submitted after it, which a Vulkan semaphore wait in a
//! batch of its own would not (later batches start without it), so waits are kept and carried
//! by the lane's next batch. Every batch also signals the lane's own timeline, which the swap
//! chain waits for before it presents, and waits for the batch before it: D3D12 runs a queue's
//! `ExecuteCommandLists` one after another, their writes visible to the next (resources decay to
//! `COMMON` between them), where Vulkan's batches on a queue may overlap.
//!
//! Textures start in no layout: the first submission after one is made changes them to
//! `GENERAL` first ([`Device::take_new_textures`]), in a batch of its own that waits only for the
//! init batch before it and signals the init fence, which batches on other lanes wait for once.
//! The same batch zeroes the memory of card heaps made since ([`Device::take_new_heaps`]), as
//! D3D12's heaps start.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use ash::vk;

use crate::device::{Device, Queue, QueueKind};
use crate::error::{Error, Result};
use crate::fence::Fence;
use crate::list::{Barrier, List, State};
use crate::memory::Heap;
use crate::view::BufferView;

/// Views no slot holds any more, each batch with the value of every lane then.
type Retired = VecDeque<(Vec<(Weak<Lane>, u64)>, Vec<Arc<BufferView>>)>;

/// What a device's lanes share: the init fence, the lanes made, retired views, whether the
/// device is lost, and the fence events.
pub struct Lanes {
    device: Arc<Device>,
    /// What every batch waits for: the layouts of the textures made before it, and the zeros
    /// of the card heaps.
    init_fence: Fence,
    init_value: Mutex<u64>,
    made: Mutex<Vec<Weak<Lane>>>,
    retired: Mutex<Retired>,
    lost: Mutex<Option<String>>,
    events: Events,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Lanes {
    pub fn new(device: &Arc<Device>) -> Result<Arc<Lanes>> {
        Ok(Arc::new(Lanes {
            device: device.clone(),
            init_fence: Fence::new(device, 0)?,
            init_value: Mutex::new(0),
            made: Mutex::default(),
            retired: Mutex::default(),
            lost: Mutex::new(None),
            events: Events::default(),
        }))
    }

    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// `Ok` unless the device was lost.
    pub fn alive(&self) -> Result<()> {
        match &*lock(&self.lost) {
            None => Ok(()),
            Some(why) => Err(Error::Lost(why.clone())),
        }
    }

    /// `r`, a failure of a lost device marking it lost (told once, with what the driver and the
    /// breadcrumbs say of it).
    pub fn check<T>(&self, r: Result<T>) -> Result<T> {
        r.inspect_err(|e| {
            if e.is_lost() {
                self.lose(&e.to_string());
            }
        })
    }

    fn lose(&self, why: &str) {
        let mut lost = lock(&self.lost);
        if lost.is_some() {
            return;
        }
        // (what the driver tells of the fault: its description, the faulting addresses)
        let fault = self.device.fault_report();
        tracing::error!(
            why,
            fault = fault
                .as_deref()
                .unwrap_or("none (no VK_EXT_device_fault report)"),
            "the Vulkan device is lost"
        );
        // (with breadcrumbs on: the lists the loss caught, and how far each ran)
        for (i, b) in self.device.lost_lists().iter().enumerate() {
            tracing::error!("device lost: list {i} in flight: {b}");
        }
        // (with breadcrumbs as NVIDIA's checkpoints: how far each queue's work ran)
        for q in self.device.lost_checkpoints() {
            tracing::error!("device lost: {q}");
        }
        if !self.device.caps.breadcrumbs {
            tracing::error!(
                "device lost: breadcrumbs were off, so what ran is not known \
                 (series-s-debug.cmd, or LARP_VK_BREADCRUMBS=1, turns them on)"
            );
        }
        *lost = Some(match fault {
            Some(f) => format!("{why}; fault: {f}"),
            None => why.to_owned(),
        });
    }

    /// A new lane of `kind`, on a Vulkan queue no live lane has (the kind's first, then its
    /// spare queues). D3D12's queues run apart: one may wait at a fence another signals only
    /// later, which on one Vulkan queue stops both for good (the queue stands at the wait, and
    /// what would signal it is behind it). Only where the family has no queue left do two share
    /// one, said once.
    pub fn lane(self: &Arc<Self>, kind: QueueKind) -> Result<Arc<Lane>> {
        self.alive()?;
        let timeline = self.check(Fence::new(&self.device, 0))?;
        // (the kind's lanes, under their lock until this one is among them)
        let mut made = lock(&self.made);
        made.retain(|l| l.strong_count() > 0);
        let taken: Vec<vk::Queue> = made
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|l| l.kind == kind)
            .map(|l| l.queue.raw)
            .collect();
        let first = self.device.queue(kind);
        let queue = std::iter::once(first)
            .chain(self.device.spare(kind))
            .find(|q| !taken.contains(&q.raw))
            .unwrap_or_else(|| {
                static SAID: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::warn!(
                        ?kind,
                        queues = taken.len() + 1,
                        "queues of one kind share a Vulkan queue (the family has no more): a \
                         wait for a fence another of them signals later stops them both (said \
                         once)"
                    );
                }
                first
            })
            .clone();
        let lane = Arc::new(Lane {
            lanes: self.clone(),
            kind,
            queue,
            timeline,
            state: Mutex::new(LaneState::default()),
        });
        made.push(Arc::downgrade(&lane));
        Ok(lane)
    }

    /// Destroys the views resources retired ([`Device::take_unheld_views`]) once every lane has
    /// run what was sent to it so far: the programs that may read them through the heaps
    /// (`larp-gpu` writes slots while programs read them, as the console's heaps are). Lists
    /// hold the views they push until they are reset.
    fn retire(&self) {
        let views = self.device.take_unheld_views();
        let mut retired = lock(&self.retired);
        if !views.is_empty() {
            let at = lock(&self.made)
                .iter()
                .filter_map(|w| Some((w.clone(), w.upgrade()?.sent())))
                .collect();
            retired.push_back((at, views));
        }
        // (each batch's values are at least the one's before it)
        while retired.front().is_some_and(|(at, _)| {
            at.iter().all(|(l, v)| {
                l.upgrade()
                    .is_none_or(|l| l.timeline.completed().is_ok_and(|c| c >= *v))
            })
        }) {
            retired.pop_front();
        }
    }

    /// `GetCompletedValue`: `u64::MAX` once the device is lost (as D3D12's fences read then).
    pub fn completed(&self, fence: &Fence) -> u64 {
        if self.alive().is_err() {
            return u64::MAX;
        }
        self.check(fence.completed()).unwrap_or(u64::MAX)
    }

    /// Waits on the CPU until `fence` reaches `value`, or the device is lost.
    pub fn wait(&self, fence: &Fence, value: u64) -> Result<()> {
        loop {
            self.alive()?;
            if self.check(fence.wait(value, Some(Duration::from_millis(500))))? {
                return Ok(());
            }
        }
    }

    /// `SetEventOnCompletion`: `set(arg)` once `fence` reaches `value` (at once where it has),
    /// from the device's event thread; every event is set once the device is lost.
    pub fn on_reached(
        self: &Arc<Self>,
        fence: &Arc<Fence>,
        value: u64,
        set: fn(usize),
        arg: usize,
    ) {
        if fence.completed().is_ok_and(|v| v >= value) {
            set(arg);
            return;
        }
        self.events.add(self, fence.clone(), value, set, arg);
    }

    /// Each lane's last batch, what it has run, and the waits its last batch carried with the
    /// values their fences have: the one waiting on a value not reached is the one held.
    fn said(&self) {
        let made = lock(&self.made).clone();
        for (i, l) in made.iter().filter_map(Weak::upgrade).enumerate() {
            let s = lock(&l.state);
            let waits: Vec<String> = s
                .last_waits
                .iter()
                .map(|(f, v)| {
                    let at = f
                        .completed()
                        .map_or_else(|e| e.to_string(), |c| c.to_string());
                    format!("fence {:?} to {v} (at {at})", f.raw)
                })
                .collect();
            tracing::warn!(
                queue = i,
                kind = ?l.kind,
                sent = s.value,
                ran = ?l.timeline.completed(),
                init_seen = s.init_seen,
                init_at = ?self.init_fence.completed(),
                waits = ?waits,
                "fence event: a queue's last batch"
            );
        }
    }
}

impl Drop for Lanes {
    fn drop(&mut self) {
        // (the bell, and with it the event thread's hold on the Vulkan device, goes)
        lock(&self.events.pending.0).bell = None;
    }
}

#[derive(Default)]
struct LaneState {
    /// The lane's timeline: the value its last batch signals.
    value: u64,
    /// `Wait`s the next batch carries.
    waits: Vec<(Arc<Fence>, u64)>,
    /// The `Wait`s the last batch carried, said when a fence event waits long.
    last_waits: Vec<(Arc<Fence>, u64)>,
    /// The init value this lane's batches have waited for.
    init_seen: u64,
    /// Lists that changed textures' layouts and zeroed heaps, the timeline value of the lane's
    /// batch after them, and the heaps they zeroed, held until it has run (a heap let go of at
    /// once would be freed under the fill).
    init_lists: Vec<(List, u64, Vec<Arc<Heap>>)>,
}

/// A D3D12 queue: batches on a Vulkan queue of its own, in order, with the waits asked for.
pub struct Lane {
    lanes: Arc<Lanes>,
    kind: QueueKind,
    pub queue: Queue,
    /// The lane's own timeline.
    pub timeline: Fence,
    state: Mutex<LaneState>,
}

impl Lane {
    pub fn kind(&self) -> QueueKind {
        self.kind
    }

    pub fn lanes(&self) -> &Arc<Lanes> {
        &self.lanes
    }

    /// The timeline value of the last batch sent.
    pub fn sent(&self) -> u64 {
        lock(&self.state).value
    }

    /// `Wait`: the lane's next batch waits for `fence` to reach `value`.
    pub fn wait(&self, fence: &Arc<Fence>, value: u64) {
        lock(&self.state).waits.push((fence.clone(), value));
    }

    /// `Signal`: `fence` set to `value` once what was sent so far has run.
    pub fn signal(&self, fence: &Fence, value: u64) -> Result<()> {
        self.submit(&[], &[(fence, value)]).map(|_| ())
    }

    /// `ExecuteCommandLists` of closed Vulkan lists, in order (a failure is said).
    pub fn execute(&self, lists: &[vk::CommandBuffer]) {
        if let Err(e) = self.submit(lists, &[]) {
            tracing::error!(error = %e, "ExecuteCommandLists: not submitted");
        }
    }

    /// Submits `lists` with the lane's waits, its textures' first layouts and its timeline:
    /// the timeline value the batch signals.
    pub fn submit(&self, lists: &[vk::CommandBuffer], signals: &[(&Fence, u64)]) -> Result<u64> {
        let lanes = &*self.lanes;
        let device = &lanes.device;
        lanes.alive()?;
        lanes.retire();
        let mut s = lock(&self.state);
        // (heaps an init batch zeroed, let go of once it has run)
        if s.init_lists.iter().any(|(_, _, h)| !h.is_empty()) {
            let done = lanes.check(self.timeline.completed())?;
            for (_, v, h) in &mut s.init_lists {
                if *v <= done {
                    h.clear();
                }
            }
        }
        // Card heaps and textures made since a batch last did: zeroed and changed to their
        // first layout by a batch of their own, before the lists. It waits for nothing but the
        // init batch before it (on whichever lane), so the init fence's value only rises (a
        // timeline set back is undefined) and always comes: carried with the title's `Wait`s,
        // a batch on another lane that waits for it would wait for those too, and a lane whose
        // later batch signals what they wait for would wait for itself (a stall with no list
        // running). They are taken under the init value's lock, held through the submission:
        // a batch on another lane that finds none taken then reads the value of the batch that
        // took them, and waits for it.
        let mut init = lock(&lanes.init_value);
        let heaps = device.take_new_heaps();
        let pending = device.take_new_textures();
        let init_now = if heaps.is_empty() && pending.is_empty() {
            *init
        } else {
            let done = lanes.check(self.timeline.completed())?;
            let reuse = s.init_lists.iter().position(|(_, v, _)| *v <= done);
            let mut l = match reuse {
                Some(i) => s.init_lists.swap_remove(i).0,
                None => lanes.check(List::new(device, self.kind))?,
            };
            lanes.check(l.begin())?;
            // (the zeros first: the layout changes below come after them)
            crate::memory::zero_heaps(device, l.raw, &heaps);
            let barriers: Vec<_> = pending
                .iter()
                .filter_map(|r| r.texture())
                .map(|t| Barrier::Image {
                    image: t,
                    before: State::Undefined,
                    after: State::Common,
                    mips: None,
                    layers: None,
                })
                .collect();
            l.barrier(&barriers);
            lanes.check(l.end())?;
            // (under the lock through the submission: init batches are submitted in the order
            // of their values)
            let value = *init + 1;
            let before = [(&lanes.init_fence, value - 1)];
            let r = self.queue.submit(
                device,
                &[l.raw],
                if value > 1 { &before } else { &[] },
                &[(&lanes.init_fence, value)],
            );
            // (the list is reused, and the heaps let go of, once the lane's next batch, which
            // waits for it, has run)
            let next = s.value + 1;
            s.init_lists.push((l, next, heaps));
            lanes.check(r)?;
            *init = value;
            value
        };
        drop(init);
        let mut waits: Vec<(&Fence, u64)> = Vec::with_capacity(s.waits.len() + 2);
        waits.extend(s.waits.iter().map(|(f, v)| (&**f, *v)));
        if s.value > 0 {
            waits.push((&self.timeline, s.value));
        }
        if init_now > s.init_seen {
            waits.push((&lanes.init_fence, init_now));
        }
        let value = s.value + 1;
        let mut all_signals: Vec<(&Fence, u64)> = Vec::with_capacity(signals.len() + 1);
        all_signals.extend_from_slice(signals);
        all_signals.push((&self.timeline, value));
        let r = self.queue.submit(device, lists, &waits, &all_signals);
        drop(waits);
        lanes.check(r)?;
        let s = &mut *s;
        std::mem::swap(&mut s.waits, &mut s.last_waits);
        s.waits.clear();
        s.value = value;
        s.init_seen = init_now;
        Ok(value)
    }

    /// The value of the lane's last batch, once what its next would carry (`Wait`s, textures'
    /// first layouts, heaps' zeros) is submitted: what a present waits for.
    pub fn flushed(&self) -> Result<u64> {
        let s = lock(&self.state);
        let device = &self.lanes.device;
        if s.waits.is_empty() && !device.has_new_textures() && !device.has_new_heaps() {
            return Ok(s.value);
        }
        drop(s);
        self.submit(&[], &[])
    }

    /// `UpdateTileMappings` of reserved `buffer`, after the lane's work so far and the waits
    /// queued on it.
    pub fn map_tiles(&self, buffer: &crate::Buffer, ranges: &[crate::TileRange<'_>]) -> Result<()> {
        let lanes = &*self.lanes;
        let mut s = lock(&self.state);
        let mut waits: Vec<(&Fence, u64)> = s.waits.iter().map(|(f, v)| (&**f, *v)).collect();
        if s.value > 0 {
            waits.push((&self.timeline, s.value));
        }
        let value = s.value + 1;
        let r = self.queue.map_tiles(
            &lanes.device,
            buffer,
            ranges,
            &waits,
            &[(&self.timeline, value)],
        );
        drop(waits);
        lanes.check(r)?;
        let s = &mut *s;
        std::mem::swap(&mut s.waits, &mut s.last_waits);
        s.waits.clear();
        s.value = value;
        Ok(())
    }
}

/// Events waiting for fences: one thread a device sets them, started at the first.
#[derive(Default)]
struct Events {
    pending: Arc<(Mutex<WaitList>, Condvar)>,
}

/// An event: its fence, the value it waits for, what sets it, and when it was added.
struct Entry {
    fence: Arc<Fence>,
    value: u64,
    set: fn(usize),
    arg: usize,
    at: Instant,
}

#[derive(Default)]
struct WaitList {
    entries: Vec<Entry>,
    lanes: Weak<Lanes>,
    started: bool,
    /// Bumped as entries are added.
    poked: u64,
    /// A timeline the thread waits for beside the fences, signalled to `poked` when an entry
    /// is added: the thread looks at it at once, not when its wait for the others ends.
    bell: Option<Arc<Fence>>,
}

impl Events {
    fn add(&self, lanes: &Arc<Lanes>, fence: Arc<Fence>, value: u64, set: fn(usize), arg: usize) {
        let (lock_, cv) = &*self.pending;
        let mut w = lock(lock_);
        if w.bell.is_none() {
            w.bell = Fence::new(&lanes.device, 0).ok().map(Arc::new);
            w.lanes = Arc::downgrade(lanes);
        }
        w.entries.push(Entry {
            fence,
            value,
            set,
            arg,
            at: Instant::now(),
        });
        w.poked += 1;
        if let Some(bell) = &w.bell {
            let _ = bell.signal(w.poked);
        }
        if !w.started {
            w.started = true;
            let pending = self.pending.clone();
            let spawned = std::thread::Builder::new()
                .name("larp-vk fences".into())
                .spawn(move || run(pending));
            if let Err(e) = spawned {
                tracing::error!(error = %e, "fence events: no thread");
                w.started = false;
            }
        }
        cv.notify_one();
    }
}

/// An event not set after this long is said, with what the GPU was running then.
const LONG_WAIT: Duration = Duration::from_secs(10);

/// The event thread: waits for any pending fence or the bell (a new entry), up to a few
/// milliseconds at a time, and sets the events of those reached. A lost device (or one gone)
/// sets every event (fences then read `u64::MAX`) and is told: a wait for a lost device would
/// otherwise never end, and the title would stop with nothing in the log.
fn run(pending: Arc<(Mutex<WaitList>, Condvar)>) {
    let (list, cv) = &*pending;
    let mut semaphores = Vec::new();
    let mut values = Vec::new();
    // The longest-waiting entry said last (its fence's semaphore and value), said once.
    let mut said: Option<(vk::Semaphore, u64)> = None;
    loop {
        let (lanes, bell, long) = {
            let mut w = lock(list);
            while w.entries.is_empty() {
                w = cv.wait(w).unwrap_or_else(|e| e.into_inner());
            }
            let lanes = w.lanes.upgrade();
            // Set what is reached (all of it on a lost device, and on a fence that cannot
            // be read).
            let gone = lanes.as_ref().is_none_or(|l| l.alive().is_err());
            w.entries.retain(|e| {
                let reached = gone
                    || lanes.as_ref().is_none_or(|l| {
                        l.check(e.fence.completed()).map_or(true, |c| c >= e.value)
                    });
                if reached {
                    (e.set)(e.arg);
                }
                !reached
            });
            let Some(lanes) = lanes.filter(|_| !w.entries.is_empty()) else {
                continue;
            };
            let long = w
                .entries
                .iter()
                .filter(|e| e.at.elapsed() >= LONG_WAIT)
                .min_by_key(|e| e.at)
                .map(|e| (e.fence.clone(), e.value, e.at.elapsed()));
            semaphores.clear();
            values.clear();
            semaphores.extend(w.entries.iter().map(|e| e.fence.raw));
            values.extend(w.entries.iter().map(|e| e.value));
            (lanes, w.bell.clone().map(|b| (b, w.poked + 1)), long)
        };
        if let Some((f, v, waited)) = long
            && said != Some((f.raw, v))
        {
            said = Some((f.raw, v));
            long_wait(&lanes, &f, v, waited);
        }
        if let Some((bell, next)) = &bell {
            semaphores.push(bell.raw);
            values.push(*next);
        }
        let info = vk::SemaphoreWaitInfo::default()
            .flags(vk::SemaphoreWaitFlags::ANY)
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: the device's semaphores, alive while their fences are held.
        let waited = unsafe { lanes.device.raw.wait_semaphores(&info, 4_000_000) };
        if waited == Err(vk::Result::ERROR_DEVICE_LOST) {
            // (marks the device lost; the next look sets every event)
            let _ = lanes.check::<()>(Err(Error::Vk {
                what: "vkWaitSemaphores",
                result: vk::Result::ERROR_DEVICE_LOST,
            }));
        }
    }
}

/// An event `waited` for fence `f` to reach `value`, not set: the fence's value, and with
/// breadcrumbs on the lists the GPU had begun and not ended (a list that never ends, or a
/// lane held by a wait that nothing signals, which leaves no list begun).
fn long_wait(lanes: &Lanes, f: &Fence, value: u64, waited: Duration) {
    tracing::warn!(
        value,
        fence = ?f.completed(),
        secs = waited.as_secs(),
        "fence event: not set yet: the fence has not reached the value the event waits for"
    );
    if !lanes.device.caps.breadcrumbs {
        tracing::warn!(
            "fence event: breadcrumbs are off, so what the GPU runs is not known \
             (series-s-debug.cmd, or LARP_VK_BREADCRUMBS=1, turns them on)"
        );
        return;
    }
    let running = lanes.device.lost_lists();
    if running.is_empty() {
        tracing::warn!(
            "fence event: no list is running: the queue waits for a fence nothing has signalled"
        );
        lanes.said();
    }
    for (i, b) in running.iter().enumerate() {
        tracing::warn!("fence event: list {i} running: {b}");
    }
}
