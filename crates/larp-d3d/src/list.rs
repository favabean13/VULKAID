//! Command allocators and command lists.
//!
//! A list records into a [`larp_vk::List`] taken from its allocator, which gets it back when the
//! list is reset again and reuses it once the allocator is reset (D3D12's rule: the work it
//! recorded is done by then). Root constants and the user data go into the allocator's ring of
//! upload memory, reset with it.
//!
//! Root arguments are kept as D3D12 sets them, each root parameter marked when it changes, and
//! applied at the next draw or dispatch ([`Rec::flush`]): only what changed is pushed, by the
//! per-parameter targets the pipeline's layout worked out when it was made
//! ([`crate::root::Layout`]).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use larp_vk::vk;
use larp_vk::{HeapBind, Pushed, QueueKind, State as VkState};

use crate::com::*;
use crate::descriptor::{self, Desc, INCREMENT};
use crate::device::Device;
use crate::hand::*;
use crate::own::*;
use crate::resource::Resource;
use crate::root::{Layout, User};
use crate::types::*;

/// Bytes of each chunk of an allocator's ring.
const RING_CHUNK: u64 = 4 << 20;
/// What every ring allocation is aligned to (`minUniformBufferOffsetAlignment` is at most this).
const RING_ALIGN: u64 = 256;

/// Upload memory for root constants, in chunks; allocations only go forward until the
/// allocator is reset.
#[derive(Default)]
pub(crate) struct Ring {
    chunks: Vec<(larp_vk::Buffer, *mut u8)>,
    chunk: usize,
    used: u64,
    /// Typed buffer views the lists pushed, held until they have run (a slot may be given
    /// another view before then, which retires the one the list has).
    held: Vec<Arc<larp_vk::BufferView>>,
    /// The pipeline states the lists bound, held until they have run: a state the title lets go
    /// of while a list that ran it is in flight would otherwise free the code the card runs (an
    /// instruction fault), and a new state at its address would pass for it.
    pipelines: Vec<ID3D12PipelineState>,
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

pub(crate) struct Pool {
    free: Vec<larp_vk::List>,
    used: Vec<larp_vk::List>,
    /// None while a list records from the allocator (it has the ring).
    ring: Option<Ring>,
}

pub struct Allocator {
    common: Common,
    /// Held: an object keeps its device.
    _device: Arc<Device>,
    pub(crate) pool: Mutex<Pool>,
}

impl HasCommon for Allocator {
    fn common(&self) -> &Common {
        &self.common
    }
}

fn queue_kind(ty: D3D12_COMMAND_LIST_TYPE) -> Result<QueueKind> {
    match ty.0 {
        0 => Ok(QueueKind::Graphics),
        2 => Ok(QueueKind::Compute),
        3 => Ok(QueueKind::Transfer),
        t => Err(invalid(format!("command list type {t}"))),
    }
}

/// A root argument as set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Arg {
    #[default]
    None,
    /// A descriptor table's first descriptor (its slot's address).
    Table(u64),
    /// A root view's address.
    View(u64),
}

/// One bind point's root arguments.
#[derive(Default)]
struct Bind {
    root: Option<ID3D12RootSignature>,
    args: Vec<Arg>,
    constants: Vec<u32>,
    /// Parameters changed since they were last applied.
    dirty: u64,
    /// The user data must be bound again.
    user_dirty: bool,
    /// The layout the arguments were last applied with.
    layout: Option<Arc<Layout>>,
}

impl Bind {
    fn set_root(&mut self, root: Option<&ID3D12RootSignature>) {
        if self.root.as_ref() == root {
            return;
        }
        self.root = root.cloned();
        let (params, dwords) = root.map_or((0, 0), |r| {
            (r.0.desc.params.len(), r.0.constant_dwords as usize)
        });
        self.args.clear();
        self.args.resize(params, Arg::None);
        self.constants.clear();
        self.constants.resize(dwords, 0);
        self.dirty = u64::MAX;
        self.user_dirty = true;
    }

    fn set(&mut self, param: u32, arg: Arg) {
        if let Some(a) = self.args.get_mut(param as usize) {
            *a = arg;
            self.dirty |= 1 << (param % 64);
        }
    }

    fn constants(&mut self, param: u32, values: &[u32], offset: u32) {
        let Some(root) = &self.root else { return };
        let Some(&at) = root.0.constants_at.get(param as usize) else {
            return;
        };
        let at = (at + offset) as usize;
        if let Some(to) = self.constants.get_mut(at..at + values.len()) {
            to.copy_from_slice(values);
            self.dirty |= 1 << (param % 64);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bound {
    None,
    Graphics,
    Compute,
}

pub(crate) struct Rec {
    pub(crate) vk: Option<larp_vk::List>,
    allocator: Option<ID3D12CommandAllocator>,
    ring: Ring,
    pub(crate) open: bool,
    /// The bound heaps: what the Vulkan list binds for them, and (with descriptor heaps) the
    /// addresses of their D3D12 slots, which tables name.
    views: HeapBind,
    samplers: HeapBind,
    view_slots: (usize, usize),
    sampler_slots: (usize, usize),
    /// Descriptor heaps are on: a table's images, texel buffers and samplers are pushed as slot
    /// indices of the bound heaps, its buffers and root views by address.
    heaps: bool,
    gfx: Bind,
    cmp: Bind,
    gfx_pso: Option<ID3D12PipelineState>,
    cmp_pso: Option<ID3D12PipelineState>,
    /// Which pipeline the Vulkan list has bound, and its address.
    bound: (Bound, usize),
    pushes: Vec<(u32, vk::DescriptorType, Pushed)>,
    /// The buffer the last address lookup found: its start, end and resource (most lookups of a
    /// draw are of one buffer).
    last_buffer: Option<(u64, u64, std::sync::Weak<Resource>)>,
}

// SAFETY: the list's objects are used under its lock.
unsafe impl Send for Rec {}

pub struct List {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) kind: QueueKind,
    ty: D3D12_COMMAND_LIST_TYPE,
    pub(crate) rec: Mutex<Rec>,
}

impl HasCommon for List {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl Drop for List {
    /// The Vulkan list goes back to its allocator: on D3D12 what a list recorded is the
    /// allocator's memory, and an application may release a list it submitted while the queue
    /// still runs it (only the allocator must outlive that); dropped here, its command pool and
    /// breadcrumbs would be destroyed under the running submission.
    fn drop(&mut self) {
        let rec = self.rec.get_mut().unwrap_or_else(|e| e.into_inner());
        let (vk, ring) = (rec.vk.take(), std::mem::take(&mut rec.ring));
        let Some(allocator) = rec.allocator.take() else {
            return;
        };
        let mut pool = allocator.0.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = vk {
            pool.used.push(l);
        }
        // (released while open: the allocator records again with its ring)
        if rec.open {
            pool.ring = Some(ring);
        }
    }
}

/// A root SRV or UAV at `va`, `offset` into its buffer: where the offset is off the device's
/// storage buffer alignment (D3D12 asks 4 bytes, NVIDIA's Vulkan 16) the program reads from
/// below it. Said once per pipeline and binding (the first 32), naming the pipeline.
fn misaligned(device: &Device, pipeline: &crate::com::Common, binding: u32, va: u64, offset: u64) {
    let align = device
        .vk
        .props
        .limits
        .min_storage_buffer_offset_alignment
        .max(1);
    if offset.is_multiple_of(align) {
        return;
    }
    static SAID: std::sync::Mutex<Vec<(String, u32)>> = std::sync::Mutex::new(Vec::new());
    let name = pipeline
        .name
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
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
        "root view: its address is off the storage buffer alignment; the program reads it from \
         below (said once per pipeline and binding)"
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

/// Whether a binding of type `ty` reads a heap slot by index under descriptor heaps (its other
/// types are pushed by address).
fn by_index(ty: vk::DescriptorType) -> bool {
    use vk::DescriptorType as T;
    matches!(
        ty,
        T::SAMPLED_IMAGE
            | T::STORAGE_IMAGE
            | T::UNIFORM_TEXEL_BUFFER
            | T::STORAGE_TEXEL_BUFFER
            | T::SAMPLER
    )
}

/// The index of the slot at address `at` in a heap whose slots span `slots`; the spare slot's
/// (`u32::MAX`) for a slot of another heap, which D3D12 leaves undefined.
fn slot_index(at: usize, slots: (usize, usize)) -> u32 {
    if (slots.0..slots.1).contains(&at) {
        ((at - slots.0) / INCREMENT as usize) as u32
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
            V::Null => null_pushed(ty),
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

impl Rec {
    fn vk(&mut self) -> Result<&mut larp_vk::List> {
        match &mut self.vk {
            Some(l) if self.open => Ok(l),
            _ => Err(fail("a command on a closed list")),
        }
    }

    /// The buffer at address `va`, and the offset there.
    fn buffer_at(&mut self, device: &Device, va: u64) -> Option<(Arc<Resource>, u64)> {
        // (held weakly: a list holds no reference to what it names, as on D3D12, where the
        // layer counts a buffer's references to know nothing else has it)
        if let Some((start, end, r)) = &self.last_buffer
            && (*start..*end).contains(&va)
            && let Some(r) = r.upgrade()
        {
            return Some((r, va - start));
        }
        let (r, offset) = device.buffer_at(va)?;
        let start = va - offset;
        let end = start + r.buffer().map_or(0, |b| b.size);
        self.last_buffer = Some((start, end, Arc::downgrade(&r)));
        Some((r, offset))
    }

    /// Applies the bind point's pipeline and changed root arguments before a draw or dispatch:
    /// whether there is a pipeline to run.
    fn flush(&mut self, device: &Device, compute: bool) -> Result<bool> {
        let pso = if compute {
            &self.cmp_pso
        } else {
            &self.gfx_pso
        };
        let Some(pso) = pso.clone() else {
            tracing::warn!(
                compute,
                "a draw or dispatch with no pipeline state: left out"
            );
            return Ok(false);
        };
        let state = &pso.0;
        let want = (
            if compute {
                Bound::Compute
            } else {
                Bound::Graphics
            },
            Shared::as_ptr(state) as usize,
        );
        let (views, samplers) = (self.views, self.samplers);
        if self.bound != want {
            self.vk()?.bind_sets(&state.vk, views, samplers);
            self.bound = want;
            self.ring.pipelines.push(pso.clone());
            let bind = if compute {
                &mut self.cmp
            } else {
                &mut self.gfx
            };
            if bind
                .layout
                .as_ref()
                .is_none_or(|l| !Arc::ptr_eq(l, &state.layout))
            {
                bind.layout = Some(state.layout.clone());
                bind.dirty = u64::MAX;
                bind.user_dirty = true;
            }
        }
        let layout = state.layout.clone();
        let bind = if compute { &self.cmp } else { &self.gfx };
        let user_mask = layout.user.iter().fold(0u64, |m, u| match *u {
            User::Constants(p) | User::Cbv { param: p, .. } => m | 1 << (p % 64),
            User::None => m,
        });
        if bind.user_dirty || bind.dirty & user_mask != 0 {
            self.bind_user(device, compute, &layout)?;
        }
        let bind = if compute {
            &mut self.cmp
        } else {
            &mut self.gfx
        };
        let dirty = std::mem::take(&mut bind.dirty);
        bind.user_dirty = false;
        if dirty == 0 {
            return Ok(true);
        }
        let mut pushes = std::mem::take(&mut self.pushes);
        pushes.clear();
        for (i, targets) in layout.pushes.iter().enumerate() {
            if targets.is_empty() || dirty & (1 << (i % 64)) == 0 {
                continue;
            }
            let arg = if compute {
                self.cmp.args[i]
            } else {
                self.gfx.args[i]
            };
            for t in targets.iter() {
                let pushed = match arg {
                    Arg::None => continue,
                    Arg::Table(base) => {
                        let at = base as usize + t.index as usize * INCREMENT as usize;
                        // (a table's storage buffers and structures too: through the slot's
                        // descriptor, whose bounds are checked and which may be null)
                        if self.heaps
                            && (by_index(t.ty)
                                || t.ty == vk::DescriptorType::STORAGE_BUFFER
                                || t.ty == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                        {
                            // (the bound heap holds the slot's descriptor: no need to read it)
                            let slots = if t.ty == vk::DescriptorType::SAMPLER {
                                self.sampler_slots
                            } else {
                                self.view_slots
                            };
                            pushes.push((t.binding, t.ty, Pushed::Slot(slot_index(at, slots))));
                            continue;
                        }
                        // SAFETY: a table of a live heap, as D3D12 asks of the caller.
                        let desc = unsafe { descriptor::read(at) };
                        if let Desc::View {
                            kept: Some(descriptor::Kept::Buffer(b)),
                            ..
                        } = &desc
                        {
                            self.ring.held.push(b.clone());
                        }
                        slot_pushed(&desc, t.ty)
                    }
                    Arg::View(va) if self.heaps => match t.ty {
                        vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => {
                            match self.buffer_at(device, va) {
                                None => null_pushed(t.ty),
                                Some((r, offset)) => {
                                    let s = r.structure(offset, larp_vk::Level::Top)?;
                                    Pushed::Structure(s.raw, s.address)
                                }
                            }
                        }
                        // (by address: any alignment and no lookup; a null address reads zeros)
                        vk::DescriptorType::UNIFORM_BUFFER => Pushed::Buffer {
                            buffer: vk::Buffer::null(),
                            address: va,
                            offset: 0,
                            range: 65536,
                        },
                        _ => Pushed::Buffer {
                            buffer: vk::Buffer::null(),
                            address: va,
                            offset: 0,
                            range: vk::WHOLE_SIZE,
                        },
                    },
                    Arg::View(va) => match self.buffer_at(device, va) {
                        None => null_pushed(t.ty),
                        Some((r, offset)) => {
                            let Some(b) = r.buffer() else { continue };
                            match t.ty {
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
                                    misaligned(device, &state.common, t.binding, va, offset);
                                    Pushed::Buffer {
                                        buffer: b.raw,
                                        address: b.address,
                                        offset,
                                        range: vk::WHOLE_SIZE,
                                    }
                                }
                            }
                        }
                    },
                };
                pushes.push((t.binding, t.ty, pushed));
            }
        }
        let r = self.vk().and_then(|l| device.check(l.push_root(&pushes)));
        self.pushes = pushes;
        r.map(|()| true)
    }

    /// Binds the user data: each stage's from its root constants (copied into the ring) or its
    /// constant buffer.
    fn bind_user(&mut self, device: &Device, compute: bool, layout: &Layout) -> Result<()> {
        let heaps = self.heaps;
        // each stage's buffer, the card address of its first byte, and the offset there
        let mut found = [(vk::Buffer::null(), 0u64, 0u32); 2];
        let mut written: Option<(u32, (vk::Buffer, u64, u32))> = None;
        for i in 0..2 {
            let source = layout.user[i];
            let bytes = u64::from(layout.user_bytes[i]);
            found[i] = match source {
                User::None | User::Constants(_) => {
                    if let (User::Constants(p), Some((q, at))) = (source, written)
                        && p == q
                    {
                        at
                    } else {
                        let (b, address, at, ptr) =
                            device.check(self.ring.alloc(&device.vk, bytes))?;
                        if let User::Constants(p) = source {
                            let bind = if compute { &self.cmp } else { &self.gfx };
                            let root = bind
                                .root
                                .as_ref()
                                .ok_or_else(|| fail("no root signature"))?;
                            let first = root.0.constants_at[p as usize] as usize;
                            let count = match root.0.desc.params[p as usize].kind {
                                crate::root::Kind::Constants { count, .. } => count as usize,
                                _ => 0,
                            };
                            let values = &bind.constants[first..first + count];
                            // SAFETY: `bytes` (at least the values') of the ring at `ptr`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    values.as_ptr().cast::<u8>(),
                                    ptr,
                                    count * 4,
                                )
                            };
                            written = Some((p, (b, address, at)));
                        }
                        (b, address, at)
                    }
                }
                User::Cbv { param, index } => {
                    let arg = if compute {
                        self.cmp.args[param as usize]
                    } else {
                        self.gfx.args[param as usize]
                    };
                    match arg {
                        // (with descriptor heaps the address is what is pushed: no lookup)
                        Arg::View(va) if heaps => (vk::Buffer::null(), va, 0),
                        Arg::View(va) => match self.buffer_at(device, va) {
                            Some((r, offset)) => {
                                r.buffer().map_or((vk::Buffer::null(), 0, 0), |b| {
                                    (b.raw, b.address, offset as u32)
                                })
                            }
                            None => (vk::Buffer::null(), 0, 0),
                        },
                        Arg::Table(base) => {
                            let at = base as usize + index as usize * INCREMENT as usize;
                            // SAFETY: a table of a live heap.
                            match unsafe { descriptor::read(at) } {
                                Desc::Cbv {
                                    buffer,
                                    address,
                                    offset,
                                    ..
                                } => (buffer, address, offset as u32),
                                _ => (vk::Buffer::null(), 0, 0),
                            }
                        }
                        Arg::None => (vk::Buffer::null(), 0, 0),
                    }
                }
            };
        }
        if heaps {
            // Each stage's address on its own (no set ties them to one buffer); none read
            // zeros from the ring.
            let mut addresses = found.map(|(_, a, at)| a + u64::from(at));
            if addresses.contains(&0) {
                let (_, address, at, ptr) = device.check(self.ring.alloc(&device.vk, 256))?;
                // SAFETY: 256 bytes of the ring at `ptr`.
                unsafe { std::ptr::write_bytes(ptr, 0, 256) };
                for a in &mut addresses {
                    if *a == 0 {
                        *a = address + u64::from(at);
                    }
                }
            }
            let l = self.vk()?;
            return device.check(l.user_addresses(addresses));
        }
        let mut buffer = vk::Buffer::null();
        let mut address = 0;
        let mut offsets = [0u32; 2];
        for (i, &(b, a, at)) in found.iter().enumerate() {
            if i == 1 && buffer != vk::Buffer::null() && b != buffer {
                // Both stages' user data come from one buffer (one set); the pixel stage's from
                // another is read from the first's.
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        "user data of two stages in two buffers: the pixel stage's misread"
                    )
                });
                offsets[1] = offsets[0];
                continue;
            }
            if b != vk::Buffer::null() {
                buffer = b;
                address = a;
            }
            offsets[i] = at;
        }
        if buffer == vk::Buffer::null() {
            let (b, a, at, _) = device.check(self.ring.alloc(&device.vk, 256))?;
            buffer = b;
            address = a;
            offsets = [at, at];
        }
        let l = self.vk()?;
        device.check(l.bind_user(buffer, address, offsets))
    }
}

impl List {
    fn rec(&self) -> std::sync::MutexGuard<'_, Rec> {
        self.rec.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs `f` on the open Vulkan list, warning where it fails or the list is closed (D3D12's
    /// recording methods return nothing; the list's `Close` fails instead).
    fn record(&self, what: &str, f: impl FnOnce(&mut Rec, &Device) -> Result<()>) {
        let mut rec = self.rec();
        if !rec.open {
            tracing::warn!(what, "a command on a closed list: left out");
            return;
        }
        if let Err(e) = f(&mut rec, &self.device) {
            tracing::warn!(what, error = %e, "command left out");
        }
    }

    /// The open Vulkan list for work of a caller's own (an upscaler's): the list's bindings are
    /// set again at its next draw or dispatch.
    pub fn with_vk<R>(&self, f: impl FnOnce(&mut larp_vk::List) -> R) -> Option<R> {
        let mut rec = self.rec();
        let r = f(rec.vk().ok()?);
        rec.bound = (Bound::None, 0);
        rec.gfx.dirty = u64::MAX;
        rec.cmp.dirty = u64::MAX;
        rec.gfx.user_dirty = true;
        rec.cmp.user_dirty = true;
        Some(r)
    }
}

impl ID3D12Device {
    pub unsafe fn CreateCommandAllocator<T: Interface>(
        &self,
        ty: D3D12_COMMAND_LIST_TYPE,
    ) -> Result<T> {
        self.0.alive()?;
        queue_kind(ty)?;
        ID3D12CommandAllocator(
            Arc::new(Allocator {
                common: Common::default(),
                _device: self.0.arc(),
                pool: Mutex::new(Pool {
                    free: Vec::new(),
                    used: Vec::new(),
                    ring: Some(Ring::default()),
                }),
            })
            .into(),
        )
        .cast()
    }

    fn new_list(&self, ty: D3D12_COMMAND_LIST_TYPE) -> Result<ID3D12GraphicsCommandList> {
        let kind = queue_kind(ty)?;
        let layouts = &self.0.layouts;
        Ok(ID3D12GraphicsCommandList(
            Arc::new(List {
                common: Common::default(),
                device: self.0.arc(),
                kind,
                ty,
                rec: Mutex::new(Rec {
                    vk: None,
                    allocator: None,
                    ring: Ring::default(),
                    open: false,
                    views: layouts.view_bind(),
                    samplers: layouts.sampler_bind(),
                    view_slots: (0, 0),
                    sampler_slots: (0, 0),
                    heaps: self.0.vk.caps.descriptor_heap,
                    gfx: Bind::default(),
                    cmp: Bind::default(),
                    gfx_pso: None,
                    cmp_pso: None,
                    bound: (Bound::None, 0),
                    pushes: Vec::new(),
                    last_buffer: None,
                }),
            })
            .into(),
        ))
    }

    pub unsafe fn CreateCommandList<
        P2: Param<ID3D12CommandAllocator>,
        P3: Param<ID3D12PipelineState>,
        T: Interface,
    >(
        &self,
        _nodemask: u32,
        ty: D3D12_COMMAND_LIST_TYPE,
        allocator: P2,
        initial: P3,
    ) -> Result<T> {
        self.0.alive()?;
        let list = self.new_list(ty)?;
        // SAFETY: a list of this device's.
        unsafe { list.Reset(allocator, initial) }?;
        list.cast()
    }

    /// A list made closed, with no allocator.
    pub unsafe fn CreateCommandList1<T: Interface>(
        &self,
        _nodemask: u32,
        ty: D3D12_COMMAND_LIST_TYPE,
        _flags: D3D12_COMMAND_LIST_FLAGS,
    ) -> Result<T> {
        self.0.alive()?;
        self.new_list(ty)?.cast()
    }

    pub unsafe fn GetRaytracingAccelerationStructurePrebuildInfo(
        &self,
        pdesc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
        pinfo: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    ) {
        // SAFETY: the caller's.
        let (Some(d), Some(out)) = (unsafe { pdesc.as_ref() }, unsafe { pinfo.as_mut() }) else {
            return;
        };
        let mut geometries = Vec::new();
        // SAFETY: the caller's description.
        let inputs = unsafe { build_inputs(d, &mut geometries) };
        *out = match self.0.vk.prebuild(&inputs) {
            Ok(p) => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
                ResultDataMaxSizeInBytes: p.result,
                ScratchDataSizeInBytes: p.scratch,
                UpdateScratchDataSizeInBytes: p.update_scratch,
            },
            Err(e) => {
                tracing::warn!(error = %e, "ray-tracing prebuild: refused");
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default()
            }
        };
    }
}

/// A build's inputs in `larp_vk`'s terms, the geometries put in `geometries`.
///
/// # Safety
/// The description's arrays alive.
unsafe fn build_inputs<'a>(
    d: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    geometries: &'a mut Vec<larp_vk::Geometry>,
) -> larp_vk::BuildInputs<'a> {
    let flags = d.Flags.0 as u32;
    if d.Type.0 == 0 {
        // SAFETY: the union's member a top level has.
        let instances = unsafe { d.Anonymous.InstanceDescs };
        return larp_vk::BuildInputs::Top {
            flags,
            instances,
            count: d.NumDescs,
            pointers: d.DescsLayout.0 == 1,
        };
    }
    for i in 0..d.NumDescs as usize {
        // SAFETY: the caller's array (of descriptions or of pointers to them).
        let g = unsafe {
            if d.DescsLayout.0 == 1 {
                &**d.Anonymous.ppGeometryDescs.add(i)
            } else {
                &*d.Anonymous.pGeometryDescs.add(i)
            }
        };
        let gflags = g.Flags.0 as u32;
        // SAFETY: the union's member the type names.
        geometries.push(unsafe {
            if g.Type.0 == 0 {
                let t = &g.Anonymous.Triangles;
                larp_vk::Geometry::Triangles(larp_vk::Triangles {
                    flags: gflags,
                    transform: t.Transform3x4,
                    index_format: t.IndexFormat.0 as u32,
                    vertex_format: t.VertexFormat.0 as u32,
                    index_count: t.IndexCount,
                    vertex_count: t.VertexCount,
                    indices: t.IndexBuffer,
                    vertices: t.VertexBuffer.StartAddress,
                    vertex_stride: t.VertexBuffer.StrideInBytes,
                })
            } else {
                let a = &g.Anonymous.AABBs;
                larp_vk::Geometry::Aabbs(larp_vk::Aabbs {
                    flags: gflags,
                    count: a.AABBCount,
                    address: a.AABBs.StartAddress,
                    stride: a.AABBs.StrideInBytes,
                })
            }
        });
    }
    larp_vk::BuildInputs::Bottom { flags, geometries }
}

impl ID3D12CommandAllocator {
    pub unsafe fn Reset(&self) -> Result<()> {
        let mut pool = self.0.pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ring) = pool.ring.as_mut() else {
            return Err(fail("an allocator reset while a list records from it"));
        };
        ring.reset();
        let used = std::mem::take(&mut pool.used);
        pool.free.extend(used);
        Ok(())
    }
}

/// A resource parameter's object.
fn res<P: Param<ID3D12Resource>>(p: &P) -> Result<&Shared<Resource>> {
    p.param()
        .map(|r| &r.0)
        .ok_or_else(|| invalid("no resource"))
}

/// A subresource index's mip, layer and aspect.
fn subresource(r: &Resource, index: u32) -> (u32, u32, vk::ImageAspectFlags) {
    let (mips, layers) = match r.texture() {
        Some(t) => {
            let d = t.desc();
            (
                d.mips.max(1),
                if d.dim == vk::ImageType::TYPE_3D {
                    1
                } else {
                    d.depth_or_layers.max(1)
                },
            )
        }
        None => r.mips_layers(),
    };
    let plane = index / (mips * layers);
    let aspects = r
        .texture()
        .map_or(vk::ImageAspectFlags::COLOR, |t| t.aspects());
    let aspect = if aspects.contains(vk::ImageAspectFlags::DEPTH) {
        if plane == 1 {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::DEPTH
        }
    } else if aspects == vk::ImageAspectFlags::STENCIL {
        vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::COLOR
    };
    (index % mips, (index / mips) % layers, aspect)
}

/// D3D12's barrier sync bits as Vulkan's stages.
fn sync(bits: u32) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    if bits & 0x1 != 0 {
        return S::ALL_COMMANDS;
    }
    let pairs: [(u32, S); 16] = [
        (0x2, S::ALL_GRAPHICS),
        (0x4, S::INDEX_INPUT),
        (0x8, S::PRE_RASTERIZATION_SHADERS),
        (0x10, S::FRAGMENT_SHADER),
        (
            0x20,
            S::from_raw(S::EARLY_FRAGMENT_TESTS.as_raw() | S::LATE_FRAGMENT_TESTS.as_raw()),
        ),
        (0x40, S::COLOR_ATTACHMENT_OUTPUT),
        (0x80, S::COMPUTE_SHADER),
        (
            0x100,
            S::from_raw(S::COMPUTE_SHADER.as_raw() | S::FRAGMENT_SHADER.as_raw()),
        ),
        (0x200, S::ALL_TRANSFER),
        (0x400, S::ALL_TRANSFER),
        (0x800, S::DRAW_INDIRECT),
        (
            0x1000,
            S::from_raw(
                S::PRE_RASTERIZATION_SHADERS.as_raw()
                    | S::FRAGMENT_SHADER.as_raw()
                    | S::COMPUTE_SHADER.as_raw(),
            ),
        ),
        (
            0x2000,
            S::from_raw(S::PRE_RASTERIZATION_SHADERS.as_raw() | S::COMPUTE_SHADER.as_raw()),
        ),
        (0x4000, S::ACCELERATION_STRUCTURE_COPY_KHR),
        (
            0x8000,
            S::from_raw(S::CLEAR.as_raw() | S::COMPUTE_SHADER.as_raw()),
        ),
        (
            0x180_0000,
            S::from_raw(
                S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
                    | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw(),
            ),
        ),
    ];
    pairs
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .fold(S::NONE, |s, (_, v)| s | *v)
}

/// D3D12's barrier access bits as Vulkan's accesses.
fn access(bits: u32) -> vk::AccessFlags2 {
    use vk::AccessFlags2 as A;
    if bits == 0 {
        return A::MEMORY_READ | A::MEMORY_WRITE;
    }
    if bits & 0x8000_0000 != 0 {
        return A::NONE;
    }
    let pairs: [(u32, A); 15] = [
        (0x1, A::VERTEX_ATTRIBUTE_READ),
        (0x2, A::UNIFORM_READ),
        (0x4, A::INDEX_READ),
        (
            0x8,
            A::from_raw(A::COLOR_ATTACHMENT_READ.as_raw() | A::COLOR_ATTACHMENT_WRITE.as_raw()),
        ),
        (
            0x10,
            A::from_raw(A::SHADER_STORAGE_READ.as_raw() | A::SHADER_STORAGE_WRITE.as_raw()),
        ),
        (
            0x20,
            A::from_raw(
                A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
                    | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
            ),
        ),
        (0x40, A::DEPTH_STENCIL_ATTACHMENT_READ),
        (
            0x80,
            A::from_raw(A::SHADER_SAMPLED_READ.as_raw() | A::SHADER_STORAGE_READ.as_raw()),
        ),
        (0x200, A::INDIRECT_COMMAND_READ),
        (0x400, A::TRANSFER_WRITE),
        (0x800, A::TRANSFER_READ),
        (0x1000, A::TRANSFER_WRITE),
        (0x2000, A::TRANSFER_READ),
        (0x4000, A::ACCELERATION_STRUCTURE_READ_KHR),
        (
            0x8000,
            A::from_raw(
                A::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw()
                    | A::ACCELERATION_STRUCTURE_READ_KHR.as_raw(),
            ),
        ),
    ];
    pairs
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .fold(A::NONE, |s, (_, v)| s | *v)
}

/// The offset of texel (`x`, `y`, `z`) in a footprint of `format` (blocks of a compressed one).
fn footprint_at(
    f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    x: u32,
    y: u32,
    z: u32,
) -> u64 {
    let (bytes, block) = larp_vk::format::texel(format, aspect).unwrap_or((4, 1));
    let rows = f.Footprint.Height.div_ceil(block);
    let pitch = u64::from(f.Footprint.RowPitch);
    f.Offset
        + u64::from(z) * pitch * u64::from(rows)
        + u64::from(y / block) * pitch
        + u64::from(x / block * bytes)
}

impl ID3D12GraphicsCommandList {
    /// Lets a vendor's library record into the open list (NGX's evaluation, FidelityFX's
    /// dispatches): `record` gets the command buffer with no rendering pass open, and the list's
    /// pipeline and root arguments are bound again at its next draw or dispatch. None where the
    /// list is not open.
    pub fn record_external<R>(
        &self,
        what: &'static str,
        record: impl FnOnce(vk::CommandBuffer) -> R,
    ) -> Option<R> {
        self.0.with_vk(|l| l.record_external(what, record))
    }

    /// The open Vulkan list, for work of a caller's own; as [`Self::record_external`] its
    /// bindings are set again afterwards.
    pub fn with_vk<R>(&self, f: impl FnOnce(&mut larp_vk::List) -> R) -> Option<R> {
        self.0.with_vk(f)
    }

    /// `SetMarker`: a debug label (`metadata` 1: UTF-16 text, 0: 8-bit text; PIX's encoded
    /// events are not read).
    pub unsafe fn SetMarker(&self, metadata: u32, data: Option<*const c_void>, size: u32) {
        // SAFETY: the caller's text of `size` bytes.
        let Some(text) = (unsafe { marker_text(metadata, data, size) }) else {
            return;
        };
        self.0.record("SetMarker", |rec, _| {
            rec.vk()?.marker(&text);
            Ok(())
        });
    }

    /// `BeginEvent`: a labelled region, to `EndEvent`.
    pub unsafe fn BeginEvent(&self, metadata: u32, data: Option<*const c_void>, size: u32) {
        // SAFETY: as above.
        let text = unsafe { marker_text(metadata, data, size) }.unwrap_or_default();
        self.0.record("BeginEvent", |rec, _| {
            rec.vk()?.begin_event(&text);
            Ok(())
        });
    }

    pub unsafe fn EndEvent(&self) {
        self.0.record("EndEvent", |rec, _| {
            rec.vk()?.end_event();
            Ok(())
        });
    }

    pub unsafe fn Close(&self) -> Result<()> {
        let mut rec = self.0.rec();
        if !rec.open {
            return Err(fail("Close of a closed list"));
        }
        rec.open = false;
        let ring = std::mem::take(&mut rec.ring);
        if let Some(a) = rec.allocator.take() {
            a.0.pool.lock().unwrap_or_else(|e| e.into_inner()).ring = Some(ring);
            rec.allocator = Some(a);
        }
        rec.last_buffer = None;
        let l = rec
            .vk
            .as_mut()
            .ok_or_else(|| fail("Close of a list never reset"))?;
        self.0.device.check(l.end())
    }

    pub unsafe fn Reset<P0: Param<ID3D12CommandAllocator>, P1: Param<ID3D12PipelineState>>(
        &self,
        allocator: P0,
        initial: P1,
    ) -> Result<()> {
        let allocator = allocator
            .param()
            .ok_or_else(|| invalid("no allocator"))?
            .clone();
        let mut rec = self.0.rec();
        if rec.open {
            return Err(fail("Reset of an open list"));
        }
        let (old, previous) = (rec.vk.take(), rec.allocator.take());
        if let (Some(old), Some(previous)) = (old, previous) {
            previous
                .0
                .pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .used
                .push(old);
        }
        let (taken, ring) = {
            let mut pool = allocator.0.pool.lock().unwrap_or_else(|e| e.into_inner());
            let ring = pool
                .ring
                .take()
                .ok_or_else(|| fail("an allocator another list records from"))?;
            (pool.free.pop(), ring)
        };
        let mut l = match taken {
            Some(l) => l,
            None => self
                .0
                .device
                .check(larp_vk::List::new(&self.0.device.vk, self.0.kind))?,
        };
        if let Err(e) = self.0.device.check(l.begin()) {
            allocator
                .0
                .pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .ring = Some(ring);
            return Err(e);
        }
        rec.vk = Some(l);
        rec.allocator = Some(allocator);
        rec.ring = ring;
        rec.open = true;
        rec.gfx = Bind::default();
        rec.cmp = Bind::default();
        rec.bound = (Bound::None, 0);
        let layouts = &self.0.device.layouts;
        (rec.views, rec.samplers) = (layouts.view_bind(), layouts.sampler_bind());
        (rec.view_slots, rec.sampler_slots) = ((0, 0), (0, 0));
        rec.gfx_pso = None;
        rec.cmp_pso = None;
        if let Some(p) = initial.param() {
            if p.0.compute {
                rec.cmp_pso = Some(p.clone())
            } else {
                rec.gfx_pso = Some(p.clone())
            }
        }
        Ok(())
    }

    pub unsafe fn GetType(&self) -> D3D12_COMMAND_LIST_TYPE {
        self.0.ty
    }

    pub unsafe fn ResourceBarrier(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        self.0.record("ResourceBarrier", |rec, _| {
            let l = rec.vk()?;
            // (COMMON and PRESENT are one: the back buffers are ordinary images)
            let state = |s: D3D12_RESOURCE_STATES| match VkState::from_d3d12(s.0 as u32) {
                VkState::Present => VkState::Common,
                s => s,
            };
            for chunk in barriers.chunks(BARRIERS) {
                let mut out = [larp_vk::Barrier::Uav; BARRIERS];
                let mut n = 0;
                for b in chunk {
                    // SAFETY: the union's member the type names; the resources are the caller's,
                    // held for the call.
                    out[n] = unsafe {
                        match b.Type.0 {
                            0 => {
                                let t = &b.Anonymous.Transition;
                                let Some(r) = t.pResource.as_ref() else {
                                    continue;
                                };
                                let r = &r.0;
                                let (before, after) = (state(t.StateBefore), state(t.StateAfter));
                                if let Some(buffer) = r.buffer() {
                                    larp_vk::Barrier::Buffer {
                                        buffer,
                                        before,
                                        after,
                                    }
                                } else if let Some(image) = r.texture() {
                                    let (mips, layers) = if t.Subresource == u32::MAX {
                                        (None, None)
                                    } else {
                                        let (mip, layer, _) = subresource(r, t.Subresource);
                                        (Some((mip, 1)), Some((layer, 1)))
                                    };
                                    larp_vk::Barrier::Image {
                                        image,
                                        before,
                                        after,
                                        mips,
                                        layers,
                                    }
                                } else {
                                    continue;
                                }
                            }
                            1 => larp_vk::Barrier::Aliasing,
                            _ => larp_vk::Barrier::Uav,
                        }
                    };
                    n += 1;
                }
                l.barrier(&out[..n]);
            }
            Ok(())
        });
    }

    pub unsafe fn Barrier(&self, groups: &[D3D12_BARRIER_GROUP]) {
        self.0.record("Barrier", |rec, _| {
            let (mut src, mut dst) = (
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
                (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
            );
            let mut add = |sb: u32, sa: u32, ab: u32, aa: u32| {
                src.0 |= sync(sb);
                dst.0 |= sync(sa);
                src.1 |= access(ab);
                dst.1 |= access(aa);
            };
            let mut discards: Vec<(
                &dyn larp_vk::Texture,
                Option<(u32, u32)>,
                Option<(u32, u32)>,
            )> = Vec::new();
            for g in groups {
                let n = g.NumBarriers as usize;
                // SAFETY: the union's member the type names, of `n` barriers.
                unsafe {
                    match g.Type.0 {
                        0 => {
                            for b in std::slice::from_raw_parts(g.Anonymous.pGlobalBarriers, n) {
                                add(
                                    b.SyncBefore.0 as u32,
                                    b.SyncAfter.0 as u32,
                                    b.AccessBefore.0 as u32,
                                    b.AccessAfter.0 as u32,
                                );
                            }
                        }
                        1 => {
                            for b in std::slice::from_raw_parts(g.Anonymous.pTextureBarriers, n) {
                                add(
                                    b.SyncBefore.0 as u32,
                                    b.SyncAfter.0 as u32,
                                    b.AccessBefore.0 as u32,
                                    b.AccessAfter.0 as u32,
                                );
                                if b.LayoutBefore.0 == -1
                                    && let Some(r) = b.pResource.as_ref()
                                    && let Some(t) = r.0.texture()
                                {
                                    let sub = &b.Subresources;
                                    let (mips, layers) = if sub.NumMipLevels != 0 {
                                        let layers = (sub.NumArraySlices != 0)
                                            .then_some((sub.FirstArraySlice, sub.NumArraySlices));
                                        (Some((sub.IndexOrFirstMipLevel, sub.NumMipLevels)), layers)
                                    } else if sub.IndexOrFirstMipLevel == u32::MAX {
                                        (None, None)
                                    } else {
                                        let (mip, layer, _) =
                                            subresource(&r.0, sub.IndexOrFirstMipLevel);
                                        (Some((mip, 1)), Some((layer, 1)))
                                    };
                                    discards.push((t, mips, layers));
                                }
                            }
                        }
                        _ => {
                            for b in std::slice::from_raw_parts(g.Anonymous.pBufferBarriers, n) {
                                add(
                                    b.SyncBefore.0 as u32,
                                    b.SyncAfter.0 as u32,
                                    b.AccessBefore.0 as u32,
                                    b.AccessAfter.0 as u32,
                                );
                            }
                        }
                    }
                }
            }
            let l = rec.vk()?;
            if src.0 == vk::PipelineStageFlags2::NONE {
                src = (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE);
            }
            if dst.0 == vk::PipelineStageFlags2::NONE {
                dst = (
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
            }
            l.memory_barrier_discarding(src, dst, &discards);
            Ok(())
        });
    }

    pub unsafe fn SetDescriptorHeaps(&self, heaps: &[Option<ID3D12DescriptorHeap>]) {
        self.0.record("SetDescriptorHeaps", |rec, _| {
            for h in heaps.iter().flatten() {
                let Some(sets) = &h.0.vk else { continue };
                let slots = (
                    h.0.base(),
                    h.0.base() + h.0.slots.len() * INCREMENT as usize,
                );
                if h.0.is_sampler() {
                    (rec.samplers, rec.sampler_slots) = (sets.sampler_bind(), slots);
                } else {
                    (rec.views, rec.view_slots) = (sets.view_bind(), slots);
                }
            }
            rec.bound = (Bound::None, 0);
            Ok(())
        });
    }

    pub unsafe fn SetPipelineState<P0: Param<ID3D12PipelineState>>(&self, pso: P0) {
        let Some(p) = pso.param() else { return };
        let mut rec = self.0.rec();
        if p.0.compute {
            rec.cmp_pso = Some(p.clone());
        } else {
            rec.gfx_pso = Some(p.clone());
        }
    }

    pub unsafe fn SetGraphicsRootSignature<P0: Param<ID3D12RootSignature>>(&self, root: P0) {
        self.0.rec().gfx.set_root(root.param());
    }

    pub unsafe fn SetComputeRootSignature<P0: Param<ID3D12RootSignature>>(&self, root: P0) {
        self.0.rec().cmp.set_root(root.param());
    }

    pub unsafe fn SetGraphicsRoot32BitConstants(
        &self,
        param: u32,
        count: u32,
        data: *const std::ffi::c_void,
        offset: u32,
    ) {
        // SAFETY: the caller's `count` values.
        let values = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), count as usize) };
        self.0.rec().gfx.constants(param, values, offset);
    }

    pub unsafe fn SetComputeRoot32BitConstants(
        &self,
        param: u32,
        count: u32,
        data: *const std::ffi::c_void,
        offset: u32,
    ) {
        // SAFETY: the caller's `count` values.
        let values = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), count as usize) };
        self.0.rec().cmp.constants(param, values, offset);
    }

    pub unsafe fn SetGraphicsRoot32BitConstant(&self, param: u32, value: u32, offset: u32) {
        self.0.rec().gfx.constants(param, &[value], offset);
    }

    pub unsafe fn SetComputeRoot32BitConstant(&self, param: u32, value: u32, offset: u32) {
        self.0.rec().cmp.constants(param, &[value], offset);
    }

    pub unsafe fn SetGraphicsRootDescriptorTable(
        &self,
        param: u32,
        base: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.0.rec().gfx.set(param, Arg::Table(base.ptr));
    }

    pub unsafe fn SetComputeRootDescriptorTable(
        &self,
        param: u32,
        base: D3D12_GPU_DESCRIPTOR_HANDLE,
    ) {
        self.0.rec().cmp.set(param, Arg::Table(base.ptr));
    }

    pub unsafe fn SetGraphicsRootConstantBufferView(&self, param: u32, va: u64) {
        self.0.rec().gfx.set(param, Arg::View(va));
    }

    pub unsafe fn SetComputeRootConstantBufferView(&self, param: u32, va: u64) {
        self.0.rec().cmp.set(param, Arg::View(va));
    }

    pub unsafe fn SetGraphicsRootShaderResourceView(&self, param: u32, va: u64) {
        self.0.rec().gfx.set(param, Arg::View(va));
    }

    pub unsafe fn SetComputeRootShaderResourceView(&self, param: u32, va: u64) {
        self.0.rec().cmp.set(param, Arg::View(va));
    }

    pub unsafe fn SetGraphicsRootUnorderedAccessView(&self, param: u32, va: u64) {
        self.0.rec().gfx.set(param, Arg::View(va));
    }

    pub unsafe fn SetComputeRootUnorderedAccessView(&self, param: u32, va: u64) {
        self.0.rec().cmp.set(param, Arg::View(va));
    }

    pub unsafe fn IASetIndexBuffer(&self, view: Option<*const D3D12_INDEX_BUFFER_VIEW>) {
        self.0.record("IASetIndexBuffer", |rec, device| {
            // SAFETY: the caller's view.
            let Some(v) = view.and_then(|v| unsafe { v.as_ref() }) else {
                rec.vk()?.set_index_buffer(None);
                return Ok(());
            };
            let ty = if v.Format.0 == 57 {
                vk::IndexType::UINT16
            } else {
                vk::IndexType::UINT32
            };
            let found = rec.buffer_at(device, v.BufferLocation);
            let l = rec.vk()?;
            match &found {
                Some((r, offset)) => l.set_index_buffer(r.buffer().map(|b| (b, *offset, ty))),
                None => l.set_index_buffer(None),
            }
            Ok(())
        });
    }

    pub unsafe fn IASetVertexBuffers(
        &self,
        start: u32,
        views: Option<&[D3D12_VERTEX_BUFFER_VIEW]>,
    ) {
        self.0.record("IASetVertexBuffers", |rec, device| {
            let views = views.unwrap_or(&[]);
            let views = &views[..views.len().min(SLOTS)];
            let mut found: [Option<(Arc<Resource>, u64, u64, u64)>; SLOTS] =
                [const { None }; SLOTS];
            for (f, v) in found.iter_mut().zip(views) {
                if v.BufferLocation != 0
                    && let Some((r, offset)) = rec.buffer_at(device, v.BufferLocation)
                {
                    let (bytes, stride) = (v.SizeInBytes, v.StrideInBytes);
                    *f = Some((r, offset, u64::from(bytes), u64::from(stride)));
                }
            }
            let refs: [Option<(&larp_vk::Buffer, u64, u64, u64)>; SLOTS] =
                std::array::from_fn(|i| {
                    let (r, o, s, st) = found[i].as_ref()?;
                    Some((r.buffer()?, *o, *s, *st))
                });
            rec.vk()?.set_vertex_buffers(start, &refs[..views.len()]);
            Ok(())
        });
    }

    pub unsafe fn IASetPrimitiveTopology(&self, topology: D3D_PRIMITIVE_TOPOLOGY) {
        self.0.record("IASetPrimitiveTopology", |rec, _| {
            if let Some((t, _)) = larp_vk::d3d12::topology(topology.0 as u32) {
                rec.vk()?.set_topology(t);
            }
            Ok(())
        });
    }

    pub unsafe fn OMSetRenderTargets(
        &self,
        count: u32,
        targets: Option<*const D3D12_CPU_DESCRIPTOR_HANDLE>,
        single: bool,
        depth: Option<*const D3D12_CPU_DESCRIPTOR_HANDLE>,
    ) {
        self.0.record("OMSetRenderTargets", |rec, _| {
            let view = |ptr: usize| -> Option<(Arc<larp_vk::ImageView>, bool)> {
                // SAFETY: a handle of a live heap, as D3D12 asks of the caller.
                match unsafe { descriptor::read(ptr) } {
                    Desc::Target { view, read_only } => Some((view, read_only)),
                    _ => None,
                }
            };
            let mut colors: [Option<Arc<larp_vk::ImageView>>; TARGETS] = [const { None }; TARGETS];
            let mut n = 0;
            if let Some(t) = targets.filter(|t| !t.is_null()) {
                n = (count as usize).min(TARGETS);
                for (i, color) in colors[..n].iter_mut().enumerate() {
                    // SAFETY: the caller's handles: one (a range) or `count`.
                    let ptr = unsafe {
                        if single {
                            (*t).ptr + i * INCREMENT as usize
                        } else {
                            (*t.add(i)).ptr
                        }
                    };
                    *color = view(ptr).map(|v| v.0);
                }
            }
            // SAFETY: the caller's handle.
            let depth = depth
                .filter(|d| !d.is_null())
                .and_then(|d| view(unsafe { (*d).ptr }));
            let refs: [Option<&larp_vk::ImageView>; TARGETS] =
                std::array::from_fn(|i| colors[i].as_deref());
            rec.vk()?
                .set_targets(&refs[..n], depth.as_ref().map(|(v, ro)| (&**v, *ro)));
            Ok(())
        });
    }

    pub unsafe fn OMSetBlendFactor(&self, factor: Option<&[f32; 4]>) {
        self.0.record("OMSetBlendFactor", |rec, _| {
            rec.vk()?
                .set_blend_factor(factor.copied().unwrap_or([1.0; 4]));
            Ok(())
        });
    }

    pub unsafe fn OMSetStencilRef(&self, reference: u32) {
        self.0.record("OMSetStencilRef", |rec, _| {
            rec.vk()?.set_stencil_ref(reference);
            Ok(())
        });
    }

    pub unsafe fn OMSetDepthBounds(&self, min: f32, max: f32) {
        self.0.record("OMSetDepthBounds", |rec, _| {
            rec.vk()?.set_depth_bounds(min, max);
            Ok(())
        });
    }

    pub unsafe fn RSSetViewports(&self, viewports: &[D3D12_VIEWPORT]) {
        self.0.record("RSSetViewports", |rec, _| {
            let n = viewports.len().min(VIEWPORTS);
            let mut v = [larp_vk::Viewport::default(); VIEWPORTS];
            for (to, from) in v.iter_mut().zip(viewports) {
                *to = larp_vk::Viewport {
                    x: from.TopLeftX,
                    y: from.TopLeftY,
                    width: from.Width,
                    height: from.Height,
                    min_depth: from.MinDepth,
                    max_depth: from.MaxDepth,
                };
            }
            rec.vk()?.set_viewports(&v[..n]);
            Ok(())
        });
    }

    pub unsafe fn RSSetScissorRects(&self, rects: &[RECT]) {
        self.0.record("RSSetScissorRects", |rec, _| {
            let n = rects.len().min(VIEWPORTS);
            let mut r = [vk::Rect2D::default(); VIEWPORTS];
            for (to, from) in r.iter_mut().zip(rects) {
                *to = rect(from);
            }
            rec.vk()?.set_scissors(&r[..n]);
            Ok(())
        });
    }

    pub unsafe fn ClearRenderTargetView(
        &self,
        view: D3D12_CPU_DESCRIPTOR_HANDLE,
        color: &[f32; 4],
        rects: Option<&[RECT]>,
    ) {
        self.0.record("ClearRenderTargetView", |rec, _| {
            // SAFETY: a handle of a live heap.
            let Desc::Target { view, .. } = (unsafe { descriptor::read(view.ptr) }) else {
                return Err(invalid("not a render-target view"));
            };
            let value = if larp_vk::format::is_integer(view.format) {
                vk::ClearColorValue {
                    uint32: color.map(|c| c as i64 as u32),
                }
            } else {
                vk::ClearColorValue { float32: *color }
            };
            let r: Vec<vk::Rect2D> = rects.unwrap_or(&[]).iter().map(rect).collect();
            rec.vk()?.clear_target(&view, value, &r);
            Ok(())
        });
    }

    pub unsafe fn ClearDepthStencilView(
        &self,
        view: D3D12_CPU_DESCRIPTOR_HANDLE,
        flags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        rects: Option<&[RECT]>,
    ) {
        self.0.record("ClearDepthStencilView", |rec, _| {
            // SAFETY: a handle of a live heap.
            let Desc::Target { view, .. } = (unsafe { descriptor::read(view.ptr) }) else {
                return Err(invalid("not a depth-stencil view"));
            };
            let f = flags.0;
            let r: Vec<vk::Rect2D> = rects.unwrap_or(&[]).iter().map(rect).collect();
            rec.vk()?.clear_depth(
                &view,
                (f & 1 != 0).then_some(depth),
                (f & 2 != 0).then_some(stencil),
                &r,
            );
            Ok(())
        });
    }

    pub unsafe fn DrawInstanced(
        &self,
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        self.0.record("DrawInstanced", |rec, device| {
            if rec.flush(device, false)? {
                rec.vk()?
                    .draw(vertices, instances, first_vertex, first_instance);
            }
            Ok(())
        });
    }

    pub unsafe fn DrawIndexedInstanced(
        &self,
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) {
        self.0.record("DrawIndexedInstanced", |rec, device| {
            if rec.flush(device, false)? {
                rec.vk()?.draw_indexed(
                    indices,
                    instances,
                    first_index,
                    base_vertex,
                    first_instance,
                );
            }
            Ok(())
        });
    }

    pub unsafe fn Dispatch(&self, x: u32, y: u32, z: u32) {
        self.0.record("Dispatch", |rec, device| {
            if rec.flush(device, true)? {
                rec.vk()?.dispatch(x, y, z);
            }
            Ok(())
        });
    }

    pub unsafe fn DispatchMesh(&self, x: u32, y: u32, z: u32) {
        self.0.record("DispatchMesh", |rec, device| {
            if rec.flush(device, false)? {
                rec.vk()?.draw_mesh(x, y, z);
            }
            Ok(())
        });
    }

    pub unsafe fn ExecuteIndirect<
        P0: Param<ID3D12CommandSignature>,
        P2: Param<ID3D12Resource>,
        P4: Param<ID3D12Resource>,
    >(
        &self,
        signature: P0,
        max: u32,
        arguments: P2,
        offset: u64,
        count: P4,
        count_offset: u64,
    ) {
        self.0.record("ExecuteIndirect", |rec, device| {
            let s = &signature
                .param()
                .ok_or_else(|| invalid("no command signature"))?
                .0;
            let compute = s.kind == larp_vk::Indirect::Dispatch;
            if !rec.flush(device, compute)? {
                return Ok(());
            }
            let args = res(&arguments)?
                .buffer()
                .ok_or_else(|| invalid("arguments in a texture"))?;
            let counted = count
                .param()
                .and_then(|c| c.0.buffer())
                .map(|b| (b, count_offset));
            let l = rec.vk()?;
            device.check(l.execute_indirect(s.kind, s.stride, max, args, offset, counted))?;
            if compute && counted.is_some() {
                // (the count's own program was bound in between)
                rec.bound = (Bound::None, 0);
                rec.cmp.dirty = u64::MAX;
                rec.cmp.user_dirty = true;
            }
            Ok(())
        });
    }

    pub unsafe fn CopyBufferRegion<P0: Param<ID3D12Resource>, P2: Param<ID3D12Resource>>(
        &self,
        to: P0,
        to_offset: u64,
        from: P2,
        from_offset: u64,
        bytes: u64,
    ) {
        self.0.record("CopyBufferRegion", |rec, _| {
            let to = res(&to)?
                .buffer()
                .ok_or_else(|| invalid("a buffer copy into a texture"))?;
            let from = res(&from)?
                .buffer()
                .ok_or_else(|| invalid("a buffer copy from a texture"))?;
            rec.vk()?
                .copy_buffer(to, to_offset, from, from_offset, bytes);
            Ok(())
        });
    }

    pub unsafe fn CopyResource<P0: Param<ID3D12Resource>, P1: Param<ID3D12Resource>>(
        &self,
        to: P0,
        from: P1,
    ) {
        self.0.record("CopyResource", |rec, device| {
            let (to, from) = (res(&to)?, res(&from)?);
            let l = rec.vk()?;
            match (to.buffer(), from.buffer(), to.texture(), from.texture()) {
                (Some(t), Some(f), ..) => {
                    l.copy_buffer(t, 0, f, 0, t.size.min(f.size));
                    Ok(())
                }
                (_, _, Some(t), Some(f)) => device.check(l.copy_resource(t, f)),
                _ => Err(invalid("a copy between a buffer and a texture")),
            }
        });
    }

    pub unsafe fn CopyTextureRegion(
        &self,
        to: *const D3D12_TEXTURE_COPY_LOCATION,
        x: u32,
        y: u32,
        z: u32,
        from: *const D3D12_TEXTURE_COPY_LOCATION,
        region: Option<*const D3D12_BOX>,
    ) {
        self.0.record("CopyTextureRegion", |rec, device| {
            // SAFETY: the caller's locations and box.
            let (to, from) = unsafe { (to.as_ref(), from.as_ref()) };
            let (Some(to), Some(from)) = (to, from) else {
                return Err(invalid("no location"));
            };
            // SAFETY: as above.
            let region = region.and_then(|r| unsafe { r.as_ref() }).copied();
            let (Some(tr), Some(fr)) = (to.pResource.as_ref(), from.pResource.as_ref()) else {
                return Err(invalid("no resource"));
            };
            let (tr, fr) = (&tr.0, &fr.0);
            let l = rec.vk()?;
            // SAFETY: the union's member the type names.
            unsafe {
                match (to.Type.0, from.Type.0) {
                    (0, 0) => {
                        let (tt, ft) = (tr.texture(), fr.texture());
                        let (Some(tt), Some(ft)) = (tt, ft) else {
                            return Err(invalid("not textures"));
                        };
                        let b = region.map(|b| larp_vk::Box3 {
                            left: b.left,
                            top: b.top,
                            front: b.front,
                            right: b.right,
                            bottom: b.bottom,
                            back: b.back,
                        });
                        device.check(l.copy_image(
                            tt,
                            subresource(tr, to.Anonymous.SubresourceIndex),
                            vk::Offset3D {
                                x: x as i32,
                                y: y as i32,
                                z: z as i32,
                            },
                            ft,
                            subresource(fr, from.Anonymous.SubresourceIndex),
                            b,
                        ))
                    }
                    (0, _) => {
                        let tt = tr.texture().ok_or_else(|| invalid("not a texture"))?;
                        let fb = fr.buffer().ok_or_else(|| invalid("not a buffer"))?;
                        let sub = subresource(tr, to.Anonymous.SubresourceIndex);
                        let f = from.Anonymous.PlacedFootprint;
                        let format = tt.desc().format;
                        let (ox, oy, oz) = region.map_or((0, 0, 0), |b| (b.left, b.top, b.front));
                        let (w, h, d) = region.map_or(
                            (f.Footprint.Width, f.Footprint.Height, f.Footprint.Depth),
                            |b| (b.right - b.left, b.bottom - b.top, b.back - b.front),
                        );
                        let footprint = larp_vk::Footprint {
                            offset: footprint_at(&f, format, sub.2, ox, oy, oz),
                            row_pitch: f.Footprint.RowPitch,
                            width: w,
                            height: h,
                            depth: d.max(1),
                            slice_height: f.Footprint.Height,
                        };
                        device.check(l.copy_buffer_to_image(
                            tt,
                            sub,
                            vk::Offset3D {
                                x: x as i32,
                                y: y as i32,
                                z: z as i32,
                            },
                            fb,
                            footprint,
                        ))
                    }
                    (_, 0) => {
                        let tb = tr.buffer().ok_or_else(|| invalid("not a buffer"))?;
                        let ft = fr.texture().ok_or_else(|| invalid("not a texture"))?;
                        let sub = subresource(fr, from.Anonymous.SubresourceIndex);
                        let f = to.Anonymous.PlacedFootprint;
                        let format = ft.desc().format;
                        let (ox, oy, oz) = region.map_or((0, 0, 0), |b| (b.left, b.top, b.front));
                        let (w, h, d) = region.map_or(
                            (f.Footprint.Width, f.Footprint.Height, f.Footprint.Depth),
                            |b| (b.right - b.left, b.bottom - b.top, b.back - b.front),
                        );
                        let footprint = larp_vk::Footprint {
                            offset: footprint_at(&f, format, sub.2, x, y, z),
                            row_pitch: f.Footprint.RowPitch,
                            width: w,
                            height: h,
                            depth: d.max(1),
                            slice_height: f.Footprint.Height,
                        };
                        device.check(l.copy_image_to_buffer(
                            tb,
                            footprint,
                            ft,
                            sub,
                            vk::Offset3D {
                                x: ox as i32,
                                y: oy as i32,
                                z: oz as i32,
                            },
                        ))
                    }
                    _ => Err(invalid("a copy between two footprints")),
                }
            }
        });
    }

    pub unsafe fn ResolveSubresource<P0: Param<ID3D12Resource>, P2: Param<ID3D12Resource>>(
        &self,
        to: P0,
        to_sub: u32,
        from: P2,
        from_sub: u32,
        format: DXGI_FORMAT,
    ) {
        self.0.record("ResolveSubresource", |rec, device| {
            resolve(
                rec,
                device,
                res(&to)?,
                to_sub,
                res(&from)?,
                from_sub,
                format,
                None,
            )
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ResolveSubresourceRegion<P0: Param<ID3D12Resource>, P4: Param<ID3D12Resource>>(
        &self,
        to: P0,
        to_sub: u32,
        x: u32,
        y: u32,
        from: P4,
        from_sub: u32,
        src_rect: Option<*const RECT>,
        format: DXGI_FORMAT,
        _mode: D3D12_RESOLVE_MODE,
    ) {
        self.0.record("ResolveSubresourceRegion", |rec, device| {
            // SAFETY: the caller's rectangle.
            let r = src_rect.and_then(|r| unsafe { r.as_ref() }).map(rect);
            if r.is_some_and(|r| r.offset.x != x as i32 || r.offset.y != y as i32)
                || (r.is_none() && (x, y) != (0, 0))
            {
                tracing::warn!("a resolve to another place than its source's: resolved in place");
            }
            resolve(
                rec,
                device,
                res(&to)?,
                to_sub,
                res(&from)?,
                from_sub,
                format,
                r,
            )
        });
    }

    pub unsafe fn BeginQuery<P0: Param<ID3D12QueryHeap>>(
        &self,
        heap: P0,
        _ty: D3D12_QUERY_TYPE,
        index: u32,
    ) {
        self.0.record("BeginQuery", |rec, _| {
            let h = heap.param().ok_or_else(|| invalid("no query heap"))?;
            rec.vk()?.begin_query(&h.0.vk, index);
            Ok(())
        });
    }

    pub unsafe fn EndQuery<P0: Param<ID3D12QueryHeap>>(
        &self,
        heap: P0,
        _ty: D3D12_QUERY_TYPE,
        index: u32,
    ) {
        self.0.record("EndQuery", |rec, _| {
            let h = heap.param().ok_or_else(|| invalid("no query heap"))?;
            rec.vk()?.end_query(&h.0.vk, index);
            Ok(())
        });
    }

    pub unsafe fn ResolveQueryData<P0: Param<ID3D12QueryHeap>, P4: Param<ID3D12Resource>>(
        &self,
        heap: P0,
        _ty: D3D12_QUERY_TYPE,
        first: u32,
        count: u32,
        to: P4,
        offset: u64,
    ) {
        self.0.record("ResolveQueryData", |rec, _| {
            let h = heap.param().ok_or_else(|| invalid("no query heap"))?;
            let b = res(&to)?
                .buffer()
                .ok_or_else(|| invalid("query data into a texture"))?;
            rec.vk()?.resolve_queries(&h.0.vk, first, count, b, offset);
            Ok(())
        });
    }

    pub unsafe fn BuildRaytracingAccelerationStructure(
        &self,
        desc: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
        postbuild: Option<&[D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC]>,
    ) {
        self.0
            .record("BuildRaytracingAccelerationStructure", |rec, device| {
                // SAFETY: the caller's description.
                let d = unsafe { desc.as_ref() }.ok_or_else(|| invalid("no description"))?;
                let level = if d.Inputs.Type.0 == 0 {
                    larp_vk::Level::Top
                } else {
                    larp_vk::Level::Bottom
                };
                let at = |rec: &mut Rec, va: u64| {
                    rec.buffer_at(device, va)
                        .ok_or_else(|| invalid("no buffer at a structure's address"))
                };
                let (dest, offset) = at(rec, d.DestAccelerationStructureData)?;
                let to = dest.structure(offset, level)?;
                let from = if d.SourceAccelerationStructureData != 0 {
                    let (r, o) = at(rec, d.SourceAccelerationStructureData)?;
                    Some(r.structure(o, level)?)
                } else {
                    None
                };
                let mut compacted = None;
                for p in postbuild.unwrap_or(&[]) {
                    if p.InfoType.0 == 0 {
                        compacted = Some(at(rec, p.DestBuffer)?);
                    } else {
                        tracing::warn!(
                            ty = p.InfoType.0,
                            "ray-tracing postbuild information: left out"
                        );
                    }
                }
                let mut geometries = Vec::new();
                // SAFETY: the caller's description.
                let inputs = unsafe { build_inputs(&d.Inputs, &mut geometries) };
                let compacted = compacted
                    .as_ref()
                    .and_then(|(r, o)| Some((r.buffer()?, *o)));
                let scratch = d.ScratchAccelerationStructureData;
                device.check(rec.vk()?.build_structure(
                    &to,
                    &inputs,
                    from.as_deref(),
                    scratch,
                    compacted,
                ))
            });
    }

    pub unsafe fn CopyRaytracingAccelerationStructure(
        &self,
        to: u64,
        from: u64,
        mode: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE,
    ) {
        self.0
            .record("CopyRaytracingAccelerationStructure", |rec, device| {
                let mode = match mode.0 {
                    0 => larp_vk::CopyMode::Clone,
                    1 => larp_vk::CopyMode::Compact,
                    m => return Err(invalid(format!("structure copy mode {m}"))),
                };
                let (fr, fo) = rec
                    .buffer_at(device, from)
                    .ok_or_else(|| invalid("no source structure"))?;
                let source = fr
                    .existing_structure(fo)
                    .ok_or_else(|| invalid("a copy of a structure never built"))?;
                let (tr, to_offset) = rec
                    .buffer_at(device, to)
                    .ok_or_else(|| invalid("no buffer for the copy"))?;
                let dest = tr.structure(to_offset, source.level)?;
                device.check(rec.vk()?.copy_structure(&dest, &source, mode))
            });
    }

    pub unsafe fn WriteBufferImmediate(
        &self,
        count: u32,
        params: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
        _modes: Option<*const D3D12_WRITEBUFFERIMMEDIATE_MODE>,
    ) {
        self.0.record("WriteBufferImmediate", |rec, device| {
            // SAFETY: the caller's `count` parameters.
            let params = unsafe { std::slice::from_raw_parts(params, count as usize) };
            let found: Vec<_> = params
                .iter()
                .filter_map(|p| rec.buffer_at(device, p.Dest).map(|(r, o)| (r, o, p.Value)))
                .collect();
            let writes: Vec<_> = found
                .iter()
                .filter_map(|(r, o, v)| Some((r.buffer()?, *o, *v)))
                .collect();
            device.check(rec.vk()?.write_immediate(&writes))
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve(
    rec: &mut Rec,
    device: &Device,
    to: &Shared<Resource>,
    to_sub: u32,
    from: &Shared<Resource>,
    from_sub: u32,
    format: DXGI_FORMAT,
    region: Option<vk::Rect2D>,
) -> Result<()> {
    let (tt, ft) = (to.texture(), from.texture());
    let (Some(tt), Some(ft)) = (tt, ft) else {
        return Err(invalid("a resolve of buffers"));
    };
    let (mip, layer, _) = subresource(to, to_sub);
    let (_, from_layer, _) = subresource(from, from_sub);
    let d = format.0 as u32;
    let format = larp_vk::format::resource(d)
        .and_then(|i| larp_vk::format::view(d, i))
        .map_or(tt.desc().format, |v| v.format);
    device.check(
        rec.vk()?
            .resolve(tt, (mip, layer), ft, from_layer, format, region),
    )
}

/// D3D12's most vertex buffer slots, render targets, and viewports or scissors: the state
/// setters convert into arrays of these on the stack.
const SLOTS: usize = 32;
/// Barriers converted at once on the stack by `ResourceBarrier` (more are sent in parts).
const BARRIERS: usize = 64;
const TARGETS: usize = 8;
const VIEWPORTS: usize = 16;

fn rect(r: &RECT) -> vk::Rect2D {
    let (x, y) = (r.left.max(0), r.top.max(0));
    vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D {
            width: (r.right - x).max(0) as u32,
            height: (r.bottom - y).max(0) as u32,
        },
    }
}

/// A marker's text: UTF-16 (`metadata` 1) or 8-bit (0), up to its NUL.
///
/// # Safety
/// `data` holds `size` bytes.
unsafe fn marker_text(metadata: u32, data: Option<*const c_void>, size: u32) -> Option<String> {
    let data = data.filter(|d| !d.is_null())?;
    match metadata {
        1 => {
            // SAFETY: the caller's.
            let w = unsafe { std::slice::from_raw_parts(data.cast::<u16>(), size as usize / 2) };
            let end = w.iter().position(|&c| c == 0).unwrap_or(w.len());
            Some(String::from_utf16_lossy(&w[..end]))
        }
        0 => {
            // SAFETY: the caller's.
            let b = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) };
            let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            Some(String::from_utf8_lossy(&b[..end]).into_owned())
        }
        _ => None,
    }
}
