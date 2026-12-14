//! Root arguments, kept per bind point by the list and applied before each draw or dispatch
//! ([`List::flush_root`]), in Vulkan's terms: what a caller sets is a heap slot, a card address
//! or root constants, and a pipeline's [`RootMap`] (made once with it) says which bindings each
//! reaches. With descriptor heaps nothing is looked up per draw: a table's descriptors are its
//! slots' indices and a root view is its address. Without them, the caller resolves descriptors
//! by handle ([`Resolve`]).

use std::sync::Arc;

use ash::vk;

use crate::descriptor::HeapBind;
use crate::root::Pushed;
use crate::{List, Pipeline, Result};

/// One descriptor a root parameter reaches: set 1's `binding`, of type `ty`, from the table's
/// descriptor `index` (0 for a root view).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    pub index: u32,
}

/// Where a stage's user data (set 0's binding 0; 1 for the pixel stage) is read from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum UserFrom {
    /// Nothing reads it.
    #[default]
    None,
    /// The root constants of `param`: dwords `first..first + count` of the bind point's.
    Constants { param: u32, first: u32, count: u32 },
    /// The CBV of `param` (a root CBV), or of descriptor `index` of its table.
    Cbv { param: u32, index: u32 },
}

/// A pipeline's root parameters mapped onto its bindings.
#[derive(Debug, Default)]
pub struct RootMap {
    /// Per root parameter, the descriptors it reaches.
    pub targets: Box<[Box<[Target]>]>,
    /// The user data of every stage but the pixel stage, and of the pixel stage.
    pub user: [UserFrom; 2],
    /// Bytes each user data binding reads.
    pub user_bytes: [u32; 2],
}

impl RootMap {
    /// The parameters the user data is read from, as a mask.
    fn user_mask(&self) -> u64 {
        self.user.iter().fold(0, |m, u| match *u {
            UserFrom::Constants { param, .. } | UserFrom::Cbv { param, .. } => {
                m | 1 << (param % 64)
            }
            UserFrom::None => m,
        })
    }
}

/// A root argument as set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RootArg {
    #[default]
    None,
    /// A descriptor table: the slot of its first descriptor in the bound heap of its kind
    /// (`u32::MAX` where it is in neither), and the caller's own name for it, given back to
    /// [`Resolve::table`].
    Table { slot: u32, at: u64 },
    /// A root view's card address.
    Address(u64),
}

/// What a list asks its caller for while applying root arguments.
pub trait Resolve {
    /// Descriptor `index` of the table the caller names `at`, as a binding of type `ty` reads
    /// it: every table's without descriptor heaps; with them, a table's CBVs alone.
    fn table(&mut self, at: u64, index: u32, ty: vk::DescriptorType) -> Result<Pushed>;
    /// The root view at `address` as binding `binding` of type `ty` reads it: every one
    /// without descriptor heaps; with them, ray-tracing structures alone.
    fn address(&mut self, address: u64, ty: vk::DescriptorType, binding: u32) -> Result<Pushed>;
    /// `bytes` of upload memory that lives until the list has run: its buffer, the card
    /// address of the buffer's first byte, the offset there and the CPU's pointer.
    fn upload(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u32, *mut u8)>;
}

/// One bind point's root arguments.
#[derive(Default)]
struct Point {
    /// The pipeline bound there (null: none, or another's commands since).
    pipeline: vk::Pipeline,
    /// The map the arguments were last applied with.
    map: Option<Arc<RootMap>>,
    args: Vec<RootArg>,
    constants: Vec<u32>,
    /// Parameters set since they were applied (parameter `n` at bit `n % 64`).
    dirty: u64,
    user_dirty: bool,
}

/// A list's root arguments and the heaps its pipelines bind.
#[derive(Default)]
pub(crate) struct RootState {
    points: [Point; 2],
    heaps: (HeapBind, HeapBind),
    pushes: Vec<(u32, vk::DescriptorType, Pushed)>,
}

impl RootState {
    /// The command buffer's bindings were lost (a new recording, or another's commands): every
    /// pipeline is bound and every argument applied again.
    pub(crate) fn lost(&mut self) {
        for p in &mut self.points {
            p.pipeline = vk::Pipeline::null();
            p.dirty = u64::MAX;
            p.user_dirty = true;
        }
    }

    /// Bind point `at`'s push data was made null for another layout: its arguments are applied
    /// again.
    pub(crate) fn layout_changed(&mut self, at: usize) {
        let p = &mut self.points[at];
        p.dirty = u64::MAX;
        p.user_dirty = true;
    }

    /// Every argument forgotten, as a new recording begins.
    pub(crate) fn reset(&mut self) {
        self.points = Default::default();
    }
}

/// Whether a binding of type `ty` reads a table's descriptor through its heap slot (with
/// descriptor heaps; a table's CBVs are read by address).
fn table_by_slot(ty: vk::DescriptorType) -> bool {
    use vk::DescriptorType as T;
    matches!(
        ty,
        T::SAMPLED_IMAGE
            | T::STORAGE_IMAGE
            | T::UNIFORM_TEXEL_BUFFER
            | T::STORAGE_TEXEL_BUFFER
            | T::SAMPLER
            | T::STORAGE_BUFFER
            | T::ACCELERATION_STRUCTURE_KHR
    )
}

/// A root view at `address` read by address, as a binding of type `ty` reads it (with
/// descriptor heaps; a null address reads zeros).
fn by_address(address: u64, ty: vk::DescriptorType) -> Pushed {
    Pushed::Buffer {
        buffer: vk::Buffer::null(),
        address,
        offset: 0,
        range: if ty == vk::DescriptorType::UNIFORM_BUFFER {
            65536
        } else {
            vk::WHOLE_SIZE
        },
    }
}

impl List {
    fn point(&mut self, compute: bool) -> &mut Point {
        &mut self.root.points[usize::from(compute)]
    }

    /// The heaps pipelines bind from now on (`SetDescriptorHeaps`): a table's slot is in these.
    pub fn use_heaps(&mut self, views: HeapBind, samplers: HeapBind) {
        if self.root.heaps != (views, samplers) {
            self.root.heaps = (views, samplers);
            // (the pipelines bind them: bound again at the next draw)
            for p in &mut self.root.points {
                p.pipeline = vk::Pipeline::null();
            }
        }
    }

    /// The command buffer's bindings were disturbed by commands of a caller's own: the
    /// pipelines, heaps and root arguments are bound again at the next draw or dispatch.
    pub fn bindings_lost(&mut self) {
        self.root.lost();
        self.heaps.disturbed();
        self.bound = None;
        self.compute_pipeline = None;
    }

    /// A root signature of `params` parameters and `dwords` dwords of root constants set at a
    /// bind point: its arguments start unset.
    pub fn root_signature(&mut self, compute: bool, params: usize, dwords: usize) {
        let p = self.point(compute);
        p.args.clear();
        p.args.resize(params, RootArg::None);
        p.constants.clear();
        p.constants.resize(dwords, 0);
        p.dirty = u64::MAX;
        p.user_dirty = true;
    }

    /// Root parameter `param`'s argument (a table or a view).
    pub fn root_arg(&mut self, compute: bool, param: u32, arg: RootArg) {
        let p = self.point(compute);
        if let Some(a) = p.args.get_mut(param as usize)
            && *a != arg
        {
            *a = arg;
            p.dirty |= 1 << (param % 64);
        }
    }

    /// Root constants of `param`: `values` from dword `first` of the bind point's (the
    /// parameter's first dword plus the offset into it).
    pub fn root_constants(&mut self, compute: bool, param: u32, first: u32, values: &[u32]) {
        let p = self.point(compute);
        let at = first as usize;
        if let Some(to) = p.constants.get_mut(at..at + values.len())
            && to != values
        {
            to.copy_from_slice(values);
            p.dirty |= 1 << (param % 64);
        }
    }

    /// Binds `pipeline`, whose root parameters reach its bindings as `map` says, at its bind
    /// point, unless it is bound there.
    pub fn bind_root(&mut self, pipeline: &Pipeline, map: &Arc<RootMap>) {
        let compute = pipeline.bind_point == vk::PipelineBindPoint::COMPUTE;
        let p = &mut self.root.points[usize::from(compute)];
        if p.map.as_ref().is_none_or(|m| !Arc::ptr_eq(m, map)) {
            p.map = Some(map.clone());
            p.dirty = u64::MAX;
            p.user_dirty = true;
        }
        if p.pipeline != pipeline.raw {
            p.pipeline = pipeline.raw;
            let (views, samplers) = self.root.heaps;
            self.bind_pipeline_sets(pipeline, views, samplers);
            return;
        }
        // Bound there still, but the other point's pipeline was bound since: root arguments go
        // to this point's layout again, and with descriptor heaps the push data (one for both
        // points) is this point's again.
        if !matches!(&self.bound, Some((point, _)) if *point == pipeline.bind_point) {
            self.bound = Some((pipeline.bind_point, pipeline.root.clone()));
        }
        if pipeline.root.heap.is_some() {
            self.own_push_data(usize::from(compute));
        }
    }

    /// Applies the root arguments set since the last draw or dispatch of the bind point, after
    /// [`List::bind_root`].
    pub fn flush_root(&mut self, compute: bool, resolve: &mut dyn Resolve) -> Result<()> {
        let at = usize::from(compute);
        // (taken for the flush and put back: no count kept for each draw)
        let Some(map) = self.root.points[at].map.take() else {
            return Err(crate::Error::Other(
                "root arguments before a pipeline".into(),
            ));
        };
        let r = self.flush_root_with(compute, &map, resolve);
        self.root.points[at].map = Some(map);
        r
    }

    fn flush_root_with(
        &mut self,
        compute: bool,
        map: &RootMap,
        resolve: &mut dyn Resolve,
    ) -> Result<()> {
        let at = usize::from(compute);
        let heaps = self.device.heap.is_some();
        let p = &mut self.root.points[at];
        let dirty = std::mem::take(&mut p.dirty);
        if std::mem::take(&mut p.user_dirty) || dirty & map.user_mask() != 0 {
            self.flush_user(compute, map, heaps, resolve)?;
        }
        if dirty == 0 {
            return Ok(());
        }
        let mut pushes = std::mem::take(&mut self.root.pushes);
        pushes.clear();
        let p = &self.root.points[at];
        let mut failed = Ok(());
        for (i, targets) in map.targets.iter().enumerate() {
            if targets.is_empty() || dirty & (1 << (i % 64)) == 0 {
                continue;
            }
            let arg = p.args.get(i).copied().unwrap_or_default();
            for t in targets.iter() {
                let pushed = match arg {
                    // (with descriptor heaps an unset argument reads null, not what an earlier
                    // one left in its entry)
                    RootArg::None if heaps => Pushed::Slot(u32::MAX),
                    RootArg::None => continue,
                    RootArg::Table { slot, .. } if heaps && table_by_slot(t.ty) => {
                        Pushed::Slot(if slot == u32::MAX {
                            u32::MAX
                        } else {
                            slot.saturating_add(t.index)
                        })
                    }
                    RootArg::Table { at, .. } => match resolve.table(at, t.index, t.ty) {
                        Ok(p) => p,
                        Err(e) => {
                            failed = Err(e);
                            if !heaps {
                                continue;
                            }
                            Pushed::Slot(u32::MAX)
                        }
                    },
                    RootArg::Address(a)
                        if heaps && t.ty != vk::DescriptorType::ACCELERATION_STRUCTURE_KHR =>
                    {
                        by_address(a, t.ty)
                    }
                    RootArg::Address(a) => match resolve.address(a, t.ty, t.binding) {
                        Ok(p) => p,
                        Err(e) => {
                            failed = Err(e);
                            if !heaps {
                                continue;
                            }
                            Pushed::Slot(u32::MAX)
                        }
                    },
                };
                pushes.push((t.binding, t.ty, pushed));
            }
        }
        let r = self.push_root(&pushes);
        self.root.pushes = pushes;
        r.and(failed)
    }

    /// Binds the user data: each stage's from its root constants (copied into upload memory)
    /// or its constant buffer.
    fn flush_user(
        &mut self,
        compute: bool,
        map: &RootMap,
        heaps: bool,
        resolve: &mut dyn Resolve,
    ) -> Result<()> {
        let p = &self.root.points[usize::from(compute)];
        // each stage's buffer, the card address of its first byte, and the offset there
        let mut found = [(vk::Buffer::null(), 0u64, 0u32); 2];
        let mut written: Option<(u32, (vk::Buffer, u64, u32))> = None;
        for (i, &from) in map.user.iter().enumerate() {
            found[i] = match from {
                UserFrom::None => continue,
                UserFrom::Constants {
                    param,
                    first,
                    count,
                } => {
                    if let Some((q, at)) = written
                        && q == param
                    {
                        at
                    } else {
                        let bytes = u64::from(map.user_bytes[i]).max(u64::from(count) * 4);
                        let (b, address, at, ptr) = resolve.upload(bytes)?;
                        let (first, count) = (first as usize, count as usize);
                        let values = p.constants.get(first..first + count).unwrap_or(&[]);
                        // SAFETY: `bytes` (at least the values') of upload memory at `ptr`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                values.as_ptr().cast::<u8>(),
                                ptr,
                                values.len() * 4,
                            )
                        };
                        written = Some((param, (b, address, at)));
                        (b, address, at)
                    }
                }
                UserFrom::Cbv { param, index } => {
                    let pushed = match p.args.get(param as usize).copied().unwrap_or_default() {
                        // (with descriptor heaps the address is what is pushed: no lookup)
                        RootArg::Address(a) if heaps => {
                            by_address(a, vk::DescriptorType::UNIFORM_BUFFER)
                        }
                        RootArg::Address(a) => {
                            resolve.address(a, vk::DescriptorType::UNIFORM_BUFFER, i as u32)?
                        }
                        RootArg::Table { at, .. } => {
                            resolve.table(at, index, vk::DescriptorType::UNIFORM_BUFFER)?
                        }
                        RootArg::None => continue,
                    };
                    match pushed {
                        Pushed::Buffer {
                            buffer,
                            address,
                            offset,
                            ..
                        } if heaps => (buffer, address + offset, 0),
                        Pushed::Buffer {
                            buffer,
                            address,
                            offset,
                            ..
                        } => (buffer, address, offset as u32),
                        _ => continue,
                    }
                }
            };
        }
        if heaps {
            // Each stage's address on its own (no set ties them to one buffer); none read
            // zeros: the bound view heap's, which stay (so the address pushed is the same at
            // each flush), else zeros of the upload ring.
            let mut addresses = found.map(|(_, a, at)| a + u64::from(at));
            if addresses.contains(&0) {
                let zeros = match self.heaps.zeros() {
                    Some(z) => z,
                    None => {
                        let (_, address, at, ptr) = resolve.upload(256)?;
                        // SAFETY: 256 bytes of upload memory at `ptr`.
                        unsafe { std::ptr::write_bytes(ptr, 0, 256) };
                        address + u64::from(at)
                    }
                };
                for a in &mut addresses {
                    if *a == 0 {
                        *a = zeros;
                    }
                }
            }
            return self.user_addresses(addresses);
        }
        let mut buffer = vk::Buffer::null();
        let mut address = 0;
        let mut offsets = [0u32; 2];
        for (i, &(b, a, at)) in found.iter().enumerate() {
            if i == 1 && buffer != vk::Buffer::null() && b != buffer && b != vk::Buffer::null() {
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
            let (b, a, at, _) = resolve.upload(256)?;
            buffer = b;
            address = a;
            offsets = [at, at];
        }
        self.bind_user(buffer, address, offsets)
    }
}
