//! Command allocators and lists of the layer's own, recording straight into `larp_vk::List`s.
//!
//! A list records into a Vulkan list taken from its allocator, which gets it back when the list
//! is reset again and reuses it once the allocator is reset (D3D12's rule, which the layer keeps:
//! the work it recorded is done by then). Root constants and the user data go into the
//! allocator's ring of upload memory, reset with it.
//!
//! Root arguments are kept as the layer sets them, each root parameter marked when it changes,
//! and applied at the next draw or dispatch ([`Rec::flush`]): only what changed is pushed, by
//! the per-parameter targets the pipeline's layout worked out when it was made.

use crate::pso::{Pso, Root};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::d3d12::{fail, invalid};
use larp_vk::{Desc, HeapBind, Kept, Pushed, QueueKind, vk};
use windows::core::Result;

/// Bytes of each chunk of an allocator's ring.
const RING_CHUNK: u64 = 4 << 20;
/// What every ring allocation is aligned to (`minUniformBufferOffsetAlignment` is at most this).
const RING_ALIGN: u64 = 256;
/// The bytes from one descriptor slot to the next.
const INCREMENT: usize = larp_vk::INCREMENT as usize;

/// A command signature: what each command runs and the bytes of its arguments.
pub(crate) type Signature = (larp_vk::Indirect, u32);

/// Upload memory for root constants, in chunks; allocations only go forward until the
/// allocator is reset.
#[derive(Default)]
struct Ring {
    chunks: Vec<(larp_vk::Buffer, *mut u8)>,
    chunk: usize,
    used: u64,
    /// Typed buffer views the lists pushed, held until they have run (a slot may be given
    /// another view before then, which retires the one the list has).
    held: Vec<Arc<larp_vk::BufferView>>,
    /// The pipeline states the lists bound, held until they have run: a state let go of while a
    /// list that ran it is in flight would otherwise free the code the card runs.
    pipelines: Vec<Pso>,
}

// SAFETY: the pointers are the chunks' own mappings, used by one list at a time.
unsafe impl Send for Ring {}

impl Ring {
    fn reset(&mut self) {
        self.chunk = 0;
        self.used = 0;
        self.held.clear();
        self.pipelines.clear();
    }

    /// `bytes` of upload memory: the buffer, its card address, the offset in it and the CPU's
    /// pointer there.
    fn alloc(
        &mut self,
        device: &Arc<larp_vk::Device>,
        bytes: u64,
    ) -> larp_vk::Result<(vk::Buffer, u64, u32, *mut u8)> {
        let bytes = bytes.max(16).next_multiple_of(RING_ALIGN);
        loop {
            if let Some((b, p)) = self.chunks.get(self.chunk) {
                if self.used + bytes <= b.size {
                    let at = self.used;
                    self.used += bytes;
                    // SAFETY: inside the chunk's mapping.
                    return Ok((b.raw, b.address, at as u32, unsafe { p.add(at as usize) }));
                }
                self.chunk += 1;
                self.used = 0;
                continue;
            }
            let b = larp_vk::Buffer::committed(
                device,
                larp_vk::HeapKind::CardUpload,
                RING_CHUNK.max(bytes),
            )?;
            // SAFETY: an upload buffer's mapping, alive with it.
            let p = unsafe { b.mapped() }
                .map(|s| s.as_mut_ptr())
                .ok_or_else(|| larp_vk::Error::Other("an upload buffer with no mapping".into()))?;
            self.chunks.push((b, p));
        }
    }
}

struct Pool {
    free: Vec<larp_vk::List>,
    used: Vec<larp_vk::List>,
    /// None while a list records from the allocator (it has the ring).
    ring: Option<Ring>,
}

/// A command allocator: the Vulkan lists and upload memory of the lists recorded from it.
pub(crate) struct Allocator {
    pool: Mutex<Pool>,
}

impl Allocator {
    pub(crate) fn new() -> Arc<Allocator> {
        Arc::new(Allocator {
            pool: Mutex::new(Pool {
                free: Vec::new(),
                used: Vec::new(),
                ring: Some(Ring::default()),
            }),
        })
    }

    fn pool(&self) -> MutexGuard<'_, Pool> {
        self.pool.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `Reset`: what its lists recorded has run; their Vulkan lists and memory are reused.
    pub(crate) fn reset(&self) -> Result<()> {
        let mut pool = self.pool();
        let Some(ring) = pool.ring.as_mut() else {
            return Err(fail("an allocator reset while a list records from it"));
        };
        ring.reset();
        let used = std::mem::take(&mut pool.used);
        pool.free.extend(used);
        Ok(())
    }
}

/// A list's recording state, under its lock.
pub(crate) struct Rec {
    vk: Option<larp_vk::List>,
    allocator: Option<Arc<Allocator>>,
    ring: Ring,
    open: bool,
    /// The bound heaps: what the Vulkan list binds for them, and the addresses of their slots,
    /// which tables name.
    views: HeapBind,
    samplers: HeapBind,
    view_slots: (usize, usize),
    sampler_slots: (usize, usize),
    /// Each bind point's root signature: its arguments are the Vulkan list's
    /// ([`larp_vk::List::root_arg`]).
    roots: [Option<Root>; 2],
    psos: [Option<Pso>; 2],
    /// The pipeline state last held per bind point, by address: each is held by the ring when
    /// it changes.
    held: [usize; 2],
    /// The buffer the last address lookup found: its start, end and resource (most lookups of a
    /// draw are of one buffer).
    last_buffer: Option<(u64, u64, std::sync::Weak<larp_vk::Resource>)>,
}

// SAFETY: the list's objects are used under its lock.
unsafe impl Send for Rec {}

/// A command list of the layer's own: a handle, cloned to hold the list.
#[derive(Clone)]
pub(crate) struct List(Arc<Shared>);

pub(crate) struct Shared {
    device: crate::gpu::Device,
    kind: QueueKind,
    rec: Mutex<Rec>,
}

impl std::ops::Deref for List {
    type Target = Shared;
    fn deref(&self) -> &Shared {
        &self.0
    }
}

impl Drop for Shared {
    /// The Vulkan list goes back to its allocator: what a list recorded is the allocator's
    /// memory, and a list may go while the queue still runs it (only the allocator must outlive
    /// that).
    fn drop(&mut self) {
        let rec = self.rec.get_mut().unwrap_or_else(|e| e.into_inner());
        let (vk, ring) = (rec.vk.take(), std::mem::take(&mut rec.ring));
        let Some(allocator) = rec.allocator.take() else {
            return;
        };
        let mut pool = allocator.pool();
        if let Some(l) = vk {
            pool.used.push(l);
        }
        // (dropped while open: the allocator records again with its ring)
        if rec.open {
            pool.ring = Some(ring);
        }
    }
}

/// A root SRV or UAV at `va`, `offset` into its buffer: where the offset is off the device's
/// storage buffer alignment (D3D12 asks 4 bytes, NVIDIA's Vulkan 16) the program reads from
/// below it. Said once per pipeline and binding (the first 32), naming the pipeline.
fn misaligned(device: &larp_vk::Device, pipeline: &Pso, binding: u32, va: u64, offset: u64) {
    let align = device
        .props
        .limits
        .min_storage_buffer_offset_alignment
        .max(1);
    if offset.is_multiple_of(align) {
        return;
    }
    static SAID: Mutex<Vec<(String, u32)>> = Mutex::new(Vec::new());
    let name = pipeline.name();
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() >= 32 || said.iter().any(|(n, b)| *n == name && *b == binding) {
        return;
    }
    said.push((name.clone(), binding));
    tracing::warn!(
        pipeline = %name,
        binding,
        va = format_args!("{va:#x}"),
        offset,
        align,
        "root view: its address is off the storage buffer alignment; the program reads it from below (said once per \
         pipeline and binding)"
    );
}

/// The null descriptor of a type (robustness2's null descriptors; with descriptor heaps, a
/// heap's spare slot or the zeroed bytes of a null address).
fn null_pushed(ty: vk::DescriptorType) -> Pushed {
    use vk::DescriptorType as T;
    match ty {
        T::UNIFORM_TEXEL_BUFFER | T::STORAGE_TEXEL_BUFFER => Pushed::Texel(vk::BufferView::null()),
        T::SAMPLED_IMAGE | T::STORAGE_IMAGE => {
            Pushed::Image(vk::ImageView::null(), vk::ImageLayout::GENERAL)
        }
        T::ACCELERATION_STRUCTURE_KHR => Pushed::Structure(vk::AccelerationStructureKHR::null(), 0),
        T::SAMPLER => Pushed::Sampler(vk::Sampler::null()),
        _ => Pushed::Buffer {
            buffer: vk::Buffer::null(),
            address: 0,
            offset: 0,
            range: vk::WHOLE_SIZE,
        },
    }
}

/// The index of the slot at address `at` in a heap whose slots span `slots`; the spare slot's
/// (`u32::MAX`) for a slot of another heap, which D3D12 leaves undefined.
fn slot_index(at: usize, slots: (usize, usize)) -> u32 {
    if (slots.0..slots.1).contains(&at) {
        ((at - slots.0) / INCREMENT) as u32
    } else {
        u32::MAX
    }
}

/// A slot's descriptor as pushed for a binding of type `ty` (without descriptor heaps, or a
/// buffer's with them).
fn slot_pushed(desc: &Desc, ty: vk::DescriptorType) -> Pushed {
    use larp_vk::View as V;
    let general = vk::ImageLayout::GENERAL;
    match desc {
        Desc::View { view, .. } => match view {
            V::Sampled(v) | V::Storage(v) => Pushed::Image(v.raw, general),
            V::UniformTexel(v) | V::StorageTexel(v) => Pushed::Texel(v.raw),
            &V::Bytes {
                buffer,
                address,
                offset,
                range,
            } => Pushed::Buffer {
                buffer,
                address,
                offset,
                range,
            },
            V::Structure(s) => Pushed::Structure(s.raw, s.address),
            V::Null | V::NullOf(_) | V::Image { .. } | V::Texel { .. } => null_pushed(ty),
        },
        &Desc::Cbv {
            buffer,
            address,
            offset,
            size,
        } => Pushed::Buffer {
            buffer,
            address,
            offset,
            range: size,
        },
        Desc::Sampler(s) => Pushed::Sampler(*s),
        Desc::Empty | Desc::Target { .. } => null_pushed(ty),
    }
}

/// The buffer at address `va`, and the offset there; `last` keeps the last one found (most
/// lookups of a draw are of one buffer).
fn buffer_at(
    device: &larp_vk::Device,
    last: &mut Option<(u64, u64, std::sync::Weak<larp_vk::Resource>)>,
    va: u64,
) -> Option<(Arc<larp_vk::Resource>, u64)> {
    // (held weakly: a list holds no reference to what it names, as on D3D12, where the layer
    // counts a buffer's references to know nothing else has it)
    if let Some((start, end, r)) = last
        && (*start..*end).contains(&va)
        && let Some(r) = r.upgrade()
    {
        return Some((r, va - *start));
    }
    let (r, offset) = device.buffer_at(va)?;
    let start = va - offset;
    let end = start + r.buffer().map_or(0, |b| b.size);
    *last = Some((start, end, Arc::downgrade(&r)));
    Some((r, offset))
}

/// What a list's root arguments are looked up through: the slots tables name, the buffers at
/// root views' addresses, and the ring for root constants.
struct Resolver<'a> {
    device: &'a Arc<larp_vk::Device>,
    ring: &'a mut Ring,
    last_buffer: &'a mut Option<(u64, u64, std::sync::Weak<larp_vk::Resource>)>,
    pipeline: &'a Pso,
}

impl larp_vk::Resolve for Resolver<'_> {
    fn table(&mut self, at: u64, index: u32, ty: vk::DescriptorType) -> larp_vk::Result<Pushed> {
        let at = at as usize + index as usize * INCREMENT;
        // SAFETY: a table of a live heap, as the layer's tables are.
        let desc = unsafe { larp_vk::read_slot(at) };
        if let Desc::View {
            kept: Some(Kept::Buffer(b)),
            ..
        } = &desc
        {
            self.ring.held.push(b.clone());
        }
        Ok(slot_pushed(&desc, ty))
    }

    fn address(
        &mut self,
        va: u64,
        ty: vk::DescriptorType,
        binding: u32,
    ) -> larp_vk::Result<Pushed> {
        let Some((r, offset)) = buffer_at(self.device, self.last_buffer, va) else {
            return Ok(null_pushed(ty));
        };
        let Some(b) = r.buffer() else {
            return Ok(null_pushed(ty));
        };
        Ok(match ty {
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => {
                let s = r.structure(offset, larp_vk::Level::Top)?;
                Pushed::Structure(s.raw, s.address)
            }
            vk::DescriptorType::UNIFORM_BUFFER => Pushed::Buffer {
                buffer: b.raw,
                address: b.address,
                offset,
                range: (b.size - offset).min(65536),
            },
            _ => {
                misaligned(self.device, self.pipeline, binding, va, offset);
                Pushed::Buffer {
                    buffer: b.raw,
                    address: b.address,
                    offset,
                    range: vk::WHOLE_SIZE,
                }
            }
        })
    }

    fn upload(&mut self, bytes: u64) -> larp_vk::Result<(vk::Buffer, u64, u32, *mut u8)> {
        self.ring.alloc(self.device, bytes)
    }
}

impl List {
    /// A closed list for queue `kind` of `device`, with no allocator: [`Self::reset`] opens it.
    pub(crate) fn new(device: &crate::gpu::Device, kind: QueueKind) -> List {
        let layouts = device.heap_layouts();
        List(Arc::new(Shared {
            device: device.clone(),
            kind,
            rec: Mutex::new(Rec {
                vk: None,
                allocator: None,
                ring: Ring::default(),
                open: false,
                views: layouts.view_bind(),
                samplers: layouts.sampler_bind(),
                view_slots: (0, 0),
                sampler_slots: (0, 0),
                roots: [None, None],
                psos: [None, None],
                held: [0; 2],
                last_buffer: None,
            }),
        }))
    }

    /// A list open on `allocator`.
    pub(crate) fn open(
        device: &crate::gpu::Device,
        kind: QueueKind,
        allocator: &Arc<Allocator>,
    ) -> Result<List> {
        let list = List::new(device, kind);
        list.reset(allocator, None)?;
        Ok(list)
    }

    fn rec(&self) -> MutexGuard<'_, Rec> {
        self.rec.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list's identity, for comparisons.
    pub(crate) fn as_raw(&self) -> *const Shared {
        Arc::as_ptr(&self.0)
    }

    /// `Close`.
    pub(crate) fn close(&self) -> Result<()> {
        let mut rec = self.rec();
        if !rec.open {
            return Err(fail("Close of a closed list"));
        }
        rec.open = false;
        let ring = std::mem::take(&mut rec.ring);
        if let Some(a) = &rec.allocator {
            a.pool().ring = Some(ring);
        }
        rec.last_buffer = None;
        let l = rec
            .vk
            .as_mut()
            .ok_or_else(|| fail("Close of a list never reset"))?;
        self.device.check(l.end())
    }

    /// `Reset`: open again on `allocator`, with pipeline `initial` bound.
    pub(crate) fn reset(&self, allocator: &Arc<Allocator>, initial: Option<&Pso>) -> Result<()> {
        let mut rec = self.rec();
        if rec.open {
            return Err(fail("Reset of an open list"));
        }
        if let (Some(old), Some(previous)) = (rec.vk.take(), rec.allocator.take()) {
            previous.pool().used.push(old);
        }
        let (taken, ring) = {
            let mut pool = allocator.pool();
            let ring = pool
                .ring
                .take()
                .ok_or_else(|| fail("an allocator another list records from"))?;
            (pool.free.pop(), ring)
        };
        let begun = match taken {
            Some(l) => Ok(l),
            None => self
                .device
                .check(larp_vk::List::new(self.device.vk(), self.kind)),
        }
        .and_then(|mut l| self.device.check(l.begin()).map(|()| l));
        let mut l = match begun {
            Ok(l) => l,
            Err(e) => {
                allocator.pool().ring = Some(ring);
                return Err(e);
            }
        };
        let layouts = self.device.heap_layouts();
        (rec.views, rec.samplers) = (layouts.view_bind(), layouts.sampler_bind());
        l.use_heaps(rec.views, rec.samplers);
        rec.vk = Some(l);
        rec.allocator = Some(allocator.clone());
        rec.ring = ring;
        rec.open = true;
        rec.roots = [None, None];
        rec.held = [0; 2];
        (rec.view_slots, rec.sampler_slots) = ((0, 0), (0, 0));
        rec.psos = [None, None];
        if let Some(p) = initial {
            rec.psos[usize::from(p.native().2)] = Some(p.clone());
        }
        Ok(())
    }

    /// The command buffer of a closed list, for a submission.
    pub(crate) fn submitted(&self) -> Option<vk::CommandBuffer> {
        let rec = self.rec();
        match (&rec.vk, rec.open) {
            (Some(v), false) => Some(v.raw),
            _ => None,
        }
    }

    /// Runs `f` on the open list under one lock (none where the list is not open). `f` must
    /// not call the list's other methods.
    pub(crate) fn direct<R>(&self, f: impl FnOnce(&mut Direct<'_>) -> R) -> Option<R> {
        let mut rec = self.rec();
        if !rec.open || rec.vk.is_none() {
            return None;
        }
        Some(f(&mut Direct {
            rec: &mut rec,
            device: &self.device,
        }))
    }

    /// The open Vulkan list for a setter of fixed-function state (viewports, scissors,
    /// topology, blend factor, stencil reference, depth bounds, targets, vertex and index
    /// buffers): these keep the bound pipeline and root arguments, which a Vulkan list keeps
    /// across rendering passes, so nothing is bound again for them. Work that binds anything
    /// of its own goes through [`List::with_vk`].
    pub(crate) fn with_state<R>(&self, f: impl FnOnce(&mut larp_vk::List) -> R) -> Option<R> {
        let mut rec = self.rec();
        if !rec.open {
            return None;
        }
        Some(f(rec.vk.as_mut()?))
    }

    /// The open Vulkan list for work of a caller's own (an upscaler's): the list's bindings are
    /// set again at its next draw or dispatch.
    pub(crate) fn with_vk<R>(&self, f: impl FnOnce(&mut larp_vk::List) -> R) -> Option<R> {
        let mut rec = self.rec();
        if !rec.open {
            return None;
        }
        let l = rec.vk.as_mut()?;
        let r = f(l);
        l.bindings_lost();
        Some(r)
    }

    /// Lets a vendor's library record into the open list (NGX's evaluation, FidelityFX's
    /// dispatches): `record` gets the command buffer with no rendering pass open, and the list's
    /// pipeline and root arguments are bound again at its next draw or dispatch. None where the
    /// list is not open.
    pub(crate) fn record_external<R>(
        &self,
        what: &'static str,
        record: impl FnOnce(vk::CommandBuffer) -> R,
    ) -> Option<R> {
        self.with_vk(|l| l.record_external(what, record))
    }
}

impl Rec {
    /// Applies the bind point's pipeline and changed root arguments before a draw or dispatch:
    /// whether there is a pipeline to run.
    fn flush(&mut self, device: &crate::gpu::Device, compute: bool) -> Result<bool> {
        let Rec {
            vk,
            open,
            ring,
            last_buffer,
            psos,
            held,
            ..
        } = self;
        let at = usize::from(compute);
        // (borrowed, not cloned, for each draw)
        let Some(pso) = &psos[at] else {
            tracing::warn!(
                compute,
                "a draw or dispatch with no pipeline state: left out"
            );
            return Ok(false);
        };
        let address = pso.as_raw() as usize;
        if held[at] != address {
            held[at] = address;
            ring.pipelines.push(pso.clone());
        }
        let (Some(l), true) = (vk.as_mut(), *open) else {
            return Err(fail("a command on a closed list"));
        };
        let (pipeline, map, _) = pso.native();
        l.bind_root(pipeline, map);
        let mut resolve = Resolver {
            device: device.vk(),
            ring,
            last_buffer,
            pipeline: pso,
        };
        device.check(l.flush_root(compute, &mut resolve))?;
        Ok(true)
    }

    fn vk(&mut self) -> &mut larp_vk::List {
        self.vk
            .as_mut()
            .expect("a direct list is open with its Vulkan list")
    }
}

/// An open list under its lock ([`List::direct`]).
pub(crate) struct Direct<'a> {
    rec: &'a mut Rec,
    device: &'a crate::gpu::Device,
}

impl Direct<'_> {
    /// The Vulkan list, for commands that leave the bindings as they are (barriers).
    pub(crate) fn vk(&mut self) -> &mut larp_vk::List {
        self.rec.vk()
    }

    /// `SetDescriptorHeaps`: the view and sampler heaps tables are in.
    pub(crate) fn heaps<'h>(&mut self, heaps: impl Iterator<Item = &'h crate::slots::Heap>) {
        let rec = &mut *self.rec;
        for h in heaps {
            let Some(sets) = &h.vk else { continue };
            let slots = (h.base(), h.end());
            if h.is_sampler() {
                (rec.samplers, rec.sampler_slots) = (sets.sampler_bind(), slots);
            } else {
                (rec.views, rec.view_slots) = (sets.view_bind(), slots);
            }
        }
        let (views, samplers) = (rec.views, rec.samplers);
        rec.vk().use_heaps(views, samplers);
    }

    /// `Set*RootSignature`: the bind point's arguments start unset where the signature is
    /// another.
    pub(crate) fn root_signature(&mut self, compute: bool, root: &Root) {
        let rec = &mut *self.rec;
        let at = &mut rec.roots[usize::from(compute)];
        if at.as_ref().is_some_and(|r| Arc::ptr_eq(r, root)) {
            return;
        }
        *at = Some(root.clone());
        let (params, dwords, _) = root.shape();
        rec.vk().root_signature(compute, params, dwords as usize);
    }

    /// `SetPipelineState`.
    pub(crate) fn pipeline(&mut self, pso: &Pso) {
        let at = &mut self.rec.psos[usize::from(pso.native().2)];
        if at.as_ref() != Some(pso) {
            *at = Some(pso.clone());
        }
    }

    /// A root table at GPU handle `handle` (the slot it starts at in the bound heap holding it).
    pub(crate) fn table(&mut self, compute: bool, param: u32, handle: u64) {
        let rec = &mut *self.rec;
        let at = handle as usize;
        let slot = if (rec.sampler_slots.0..rec.sampler_slots.1).contains(&at) {
            slot_index(at, rec.sampler_slots)
        } else {
            slot_index(at, rec.view_slots)
        };
        rec.vk()
            .root_arg(compute, param, larp_vk::RootArg::Table { slot, at: handle });
    }

    /// A root CBV, SRV or UAV at GPU address `va`.
    pub(crate) fn view(&mut self, compute: bool, param: u32, va: u64) {
        self.rec
            .vk()
            .root_arg(compute, param, larp_vk::RootArg::Address(va));
    }

    /// Root constants `values` of `param`, from dword `offset` of the parameter's.
    pub(crate) fn constants(&mut self, compute: bool, param: u32, values: &[u32], offset: u32) {
        let rec = &mut *self.rec;
        let Some(&first) = rec.roots[usize::from(compute)]
            .as_ref()
            .and_then(|r| r.shape().2.get(param as usize))
        else {
            return;
        };
        rec.vk()
            .root_constants(compute, param, first + offset, values);
    }

    /// Records `f` after the bind point's flush, when it has a pipeline; what fails is left out
    /// with a warning naming `what`.
    fn flushed(&mut self, compute: bool, what: &str, f: impl FnOnce(&mut larp_vk::List)) {
        match self.rec.flush(self.device, compute) {
            Ok(true) => f(self.rec.vk()),
            Ok(false) => {}
            Err(e) => tracing::warn!(what, error = %e, "command left out"),
        }
    }

    pub(crate) fn draw(&mut self, vertices: u32, instances: u32, first: u32, first_instance: u32) {
        self.flushed(false, "a draw", |l| {
            l.draw(vertices, instances, first, first_instance)
        });
    }

    pub(crate) fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.flushed(false, "an indexed draw", |l| {
            l.draw_indexed(indices, instances, first, base, first_instance)
        });
    }

    pub(crate) fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.flushed(true, "a dispatch", |l| l.dispatch(x, y, z));
    }

    pub(crate) fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        self.flushed(false, "a mesh draw", |l| l.draw_mesh(x, y, z));
    }

    /// `ExecuteIndirect`: up to `max` commands of a signature from `arguments` at `offset`,
    /// as many as the count at `count_offset` of `count` says where there is one.
    pub(crate) fn execute_indirect(
        &mut self,
        (kind, stride): Signature,
        max: u32,
        arguments: &larp_vk::Resource,
        offset: u64,
        count: Option<&larp_vk::Resource>,
        count_offset: u64,
    ) {
        let compute = kind == larp_vk::Indirect::Dispatch;
        let r = (|| -> Result<()> {
            if !self.rec.flush(self.device, compute)? {
                return Ok(());
            }
            let args = arguments
                .buffer()
                .ok_or_else(|| invalid("arguments in a texture"))?;
            let counted = count.and_then(|c| c.buffer()).map(|b| (b, count_offset));
            let l = self.rec.vk();
            self.device
                .check(l.execute_indirect(kind, stride, max, args, offset, counted))?;
            if compute && counted.is_some() {
                // (the count's own program was bound in between)
                l.bindings_lost();
            }
            Ok(())
        })();
        if let Err(e) = r {
            tracing::warn!(error = %e, "ExecuteIndirect left out");
        }
    }
}

/// `ExecuteCommandLists`: closed lists, in order, on `queue` (one not closed is left out).
/// Gathered on the stack, 32 to a submission.
pub(crate) fn execute<'a>(queue: &crate::sync::Queue, lists: impl IntoIterator<Item = &'a List>) {
    let mut buffers = [vk::CommandBuffer::null(); 32];
    let mut n = 0;
    for l in lists {
        let Some(b) = l.submitted() else {
            tracing::warn!("a list not closed sent to a queue: left out");
            continue;
        };
        if n == buffers.len() {
            queue.execute(&buffers);
            n = 0;
        }
        buffers[n] = b;
        n += 1;
    }
    if n > 0 {
        queue.execute(&buffers[..n]);
    }
}
