//! Descriptor heaps' slots ([`SlotHeap`]): what a slot holds on the processor side ([`Desc`]),
//! and the Vulkan views a resource makes for it, kept by the resource, one per description, so
//! that a view made again each frame makes nothing new.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::{
    Buffer, BufferView, DescriptorHeaps, Device, Error, ImageView, NullKind, Resource, Result,
    Structure, TexView, View, ViewUse,
};

/// A Vulkan object a view made, kept by its resource.
#[derive(Clone)]
pub enum Kept {
    Image(Arc<ImageView>),
    Buffer(Arc<BufferView>),
    Structure(Arc<Structure>),
}

/// What a slot holds.
#[derive(Clone, Default)]
pub enum Desc {
    #[default]
    Empty,
    /// A shader-resource or unordered-access view, as a heap holds it, and the Vulkan object
    /// behind it.
    View {
        view: View,
        uav: bool,
        kept: Option<Kept>,
    },
    /// A constant buffer view: bytes `offset..offset + size` of the buffer at card address
    /// `address`.
    Cbv {
        buffer: vk::Buffer,
        address: u64,
        offset: u64,
        size: u64,
    },
    Sampler(vk::Sampler),
    /// A render-target or depth-stencil view (with read-only depth or stencil).
    Target {
        view: Arc<ImageView>,
        read_only: bool,
    },
}

impl Desc {
    /// A null texture view: reads zeros, writes go nowhere.
    pub fn null(uav: bool) -> Self {
        Self::null_of(
            if uav {
                NullKind::Storage
            } else {
                NullKind::Sampled
            },
            uav,
        )
    }

    /// A null view of the kind a shader reads it as ([`View::NullOf`]).
    pub fn null_of(kind: NullKind, uav: bool) -> Self {
        Self::View {
            view: View::NullOf(kind),
            uav,
            kept: None,
        }
    }

    /// A raw or structured view of bytes `offset..offset + range` of `b`.
    pub fn bytes(b: &Buffer, offset: u64, range: u64, uav: bool) -> Self {
        Self::View {
            view: View::Bytes {
                buffer: b.raw,
                address: b.address,
                offset,
                range: range.min(b.size.saturating_sub(offset)),
            },
            uav,
            kept: None,
        }
    }

    /// A ray-tracing structure's view.
    pub fn structure(s: Arc<Structure>) -> Self {
        Self::View {
            view: View::Structure(s.clone()),
            uav: false,
            kept: Some(Kept::Structure(s)),
        }
    }

    /// A constant buffer view of `size` bytes at `offset` of `b`.
    pub fn constants(b: &Buffer, offset: u64, size: u64) -> Self {
        Self::Cbv {
            buffer: b.raw,
            address: b.address,
            offset,
            size: size.min(b.size.saturating_sub(offset)),
        }
    }
}

/// What a resource keeps its views by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ViewKey {
    Texture(TexView),
    Buffer(vk::Format, u64, u64, bool),
}

/// A resource retires the buffer views no slot holds when its views reach twice those it held
/// after the last retiring, or this many.
const FEWEST_RETIRED: usize = 256;

fn other(what: &str) -> Error {
    Error::Other(what.to_owned())
}

impl Resource {
    /// The Vulkan view of `v`, made once.
    pub fn image_view(&self, v: TexView) -> Result<Arc<ImageView>> {
        let key = ViewKey::Texture(v);
        let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Kept::Image(i)) = views.get(&key) {
            return Ok(i.clone());
        }
        let texture = self
            .texture()
            .ok_or_else(|| other("a texture view of a buffer"))?;
        let view = Arc::new(ImageView::new(texture, v.resolve(texture), v.used)?);
        views.insert(key, Kept::Image(view.clone()));
        Ok(view)
    }

    /// The typed view of bytes `offset..offset + range` as `format`, made once. A buffer
    /// viewed at ever new places (a ring of the title's) would keep every view made: those no
    /// slot (or list) holds are retired whenever the views reach twice those held, and wait
    /// for the device's user to destroy them once the work that may read them has run
    /// ([`Device::take_unheld_views`]).
    pub fn buffer_view(
        &self,
        format: vk::Format,
        offset: u64,
        range: u64,
        storage: bool,
    ) -> Result<Arc<BufferView>> {
        let key = ViewKey::Buffer(format, offset, range, storage);
        let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Kept::Buffer(b)) = views.get(&key) {
            return Ok(b.clone());
        }
        let buffer = self
            .buffer()
            .ok_or_else(|| other("a buffer view of a texture"))?;
        let view = Arc::new(BufferView::new(buffer, format, offset, range, storage)?);
        views.insert(key, Kept::Buffer(view.clone()));
        if views.len() >= self.retire_at.load(Relaxed).max(FEWEST_RETIRED) {
            let mut retired = Vec::new();
            views.retain(|_, k| match k {
                Kept::Buffer(b) if Arc::strong_count(b) == 1 => {
                    retired.push(b.clone());
                    false
                }
                _ => true,
            });
            self.retire_at.store(views.len() * 2, Relaxed);
            drop(views);
            self.device
                .resources
                .unheld
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(retired);
        }
        Ok(view)
    }

    /// The Vulkan views kept for this resource's views.
    pub fn views_kept(&self) -> usize {
        self.views.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// The view of all of this texture for `used`: every layer, and every mip of a sampled
    /// view (one for the others, as D3D12's null descriptions give).
    pub fn whole(&self, used: ViewUse) -> Option<TexView> {
        let d = self.texture()?.desc();
        let layers = d.depth_or_layers > 1 && d.dim != vk::ImageType::TYPE_3D;
        let dim = match (d.dim, layers) {
            (vk::ImageType::TYPE_1D, false) => vk::ImageViewType::TYPE_1D,
            (vk::ImageType::TYPE_1D, true) => vk::ImageViewType::TYPE_1D_ARRAY,
            (vk::ImageType::TYPE_3D, _) => vk::ImageViewType::TYPE_3D,
            (_, false) => vk::ImageViewType::TYPE_2D,
            (_, true) => vk::ImageViewType::TYPE_2D_ARRAY,
        };
        let target = matches!(used, ViewUse::Target | ViewUse::Depth);
        Some(TexView {
            format: 0,
            dim,
            mips: (
                0,
                if used == ViewUse::Sampled {
                    u32::MAX
                } else {
                    1
                },
            ),
            layers: (0, u32::MAX),
            mapping: if target { 0 } else { crate::IDENTITY_MAPPING },
            used,
            min_lod: 0,
        })
    }

    /// A texture view of this as `v` says: by description where the slot is written so
    /// (`described`: a shader-visible heap with descriptor heaps), else the view made once.
    pub fn texture_desc(&self, v: &TexView, described: bool) -> Result<Desc> {
        let uav = v.used == ViewUse::Storage;
        if described {
            let texture = self
                .texture()
                .ok_or_else(|| other("a texture view of a buffer"))?;
            return Ok(Desc::View {
                view: View::image(texture, v.resolve(texture), uav)?,
                uav,
                kept: None,
            });
        }
        let view = self.image_view(*v)?;
        Ok(Desc::View {
            view: if uav {
                View::Storage(view.clone())
            } else {
                View::Sampled(view.clone())
            },
            uav,
            kept: Some(Kept::Image(view)),
        })
    }

    /// A view of bytes `offset..offset + range` of this buffer: typed as `format`, or raw or
    /// structured (`None`); read, or written (`storage`). Typed, by description where the slot
    /// is written so (`described`), else the view made once.
    pub fn buffer_desc(
        &self,
        format: Option<vk::Format>,
        offset: u64,
        range: u64,
        storage: bool,
        described: bool,
    ) -> Result<Desc> {
        let b = self
            .buffer()
            .ok_or_else(|| other("a buffer view of a texture"))?;
        let range = range.min(b.size.saturating_sub(offset));
        let Some(format) = format else {
            return Ok(Desc::bytes(b, offset, range, storage));
        };
        if described {
            return Ok(Desc::View {
                view: View::Texel {
                    format,
                    address: b.address + offset,
                    range,
                    storage,
                },
                uav: storage,
                kept: None,
            });
        }
        let view = self.buffer_view(format, offset, range, storage)?;
        Ok(Desc::View {
            view: if storage {
                View::StorageTexel(view.clone())
            } else {
                View::UniformTexel(view.clone())
            },
            uav: storage,
            kept: Some(Kept::Buffer(view)),
        })
    }

    /// A render-target (`used` [`ViewUse::Target`]) or depth-stencil view of `v`.
    pub fn target_desc(&self, v: TexView, read_only: bool) -> Result<Desc> {
        Ok(Desc::Target {
            view: self.image_view(v)?,
            read_only,
        })
    }
}

impl Device {
    /// The buffer views resources retired since the last call ([`Resource::buffer_view`]): to
    /// be destroyed (dropped) once every queue has run what was sent to it so far.
    pub fn take_unheld_views(&self) -> Vec<Arc<BufferView>> {
        std::mem::take(
            &mut *self
                .resources
                .unheld
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        )
    }
}

/// A slot of a [`SlotHeap`]: what a descriptor handle (CPU or GPU) points at, its address being
/// the handle, so that a handle is read without a lookup.
#[repr(C)]
pub struct Slot {
    heap: *const SlotHeap,
    index: u32,
    desc: Mutex<Desc>,
}

// SAFETY: the heap pointer is read only while the heap lives (as D3D12's handles are).
unsafe impl Send for Slot {}
// SAFETY: as above.
unsafe impl Sync for Slot {}

/// The bytes from one slot to the next (D3D12's descriptor handle increment).
pub const INCREMENT: u32 = size_of::<Slot>() as u32;

/// A descriptor heap: its slots, kept on the processor side, and, shader-visible, the Vulkan
/// descriptors the translated programs index directly ([`DescriptorHeaps`]).
pub struct SlotHeap {
    sampler: bool,
    slots: Box<[Slot]>,
    /// A shader-visible heap's Vulkan sets.
    pub vk: Option<DescriptorHeaps>,
}

impl SlotHeap {
    /// A heap of `count` slots (at least one) of samplers or of views, shader-visible or not.
    pub fn new(
        device: &Arc<Device>,
        sampler: bool,
        count: u32,
        visible: bool,
    ) -> Result<Arc<SlotHeap>> {
        let n = count.max(1);
        let vk = if visible {
            let (views, samplers) = if sampler { (1, n) } else { (n, 1) };
            Some(DescriptorHeaps::new(device, views, samplers)?)
        } else {
            None
        };
        let mut heap = Arc::new(SlotHeap {
            sampler,
            slots: Box::new([]),
            vk,
        });
        let at: *const SlotHeap = Arc::as_ptr(&heap);
        let slots: Box<[Slot]> = (0..n)
            .map(|index| Slot {
                heap: at,
                index,
                desc: Mutex::new(Desc::Empty),
            })
            .collect();
        Arc::get_mut(&mut heap).expect("just made").slots = slots;
        Ok(heap)
    }

    /// The address of its first slot: the handle of its start.
    pub fn base(&self) -> usize {
        self.slots.as_ptr() as usize
    }

    /// The address past its last slot.
    pub fn end(&self) -> usize {
        self.base() + self.slots.len() * INCREMENT as usize
    }

    /// Its slots.
    pub fn len(&self) -> u32 {
        self.slots.len() as u32
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn is_sampler(&self) -> bool {
        self.sampler
    }

    /// Writes slot `index` and, in a shader-visible heap, its Vulkan descriptor.
    pub fn write(&self, index: u32, desc: Desc) {
        if let Some(sets) = &self.vk {
            match &desc {
                Desc::View { view, .. } => sets.write_view(index, view),
                Desc::Cbv {
                    buffer,
                    address,
                    offset,
                    size,
                } => sets.write_view(
                    index,
                    &View::Bytes {
                        buffer: *buffer,
                        address: *address,
                        offset: *offset,
                        range: *size,
                    },
                ),
                Desc::Sampler(s) => sets.write_sampler(index, *s),
                Desc::Empty => {
                    if !self.sampler {
                        sets.null_views(index, 1)
                    }
                }
                Desc::Target { .. } => {}
            }
        }
        *self.slots[index as usize]
            .desc
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = desc;
    }
}

/// The slot at handle `ptr`.
///
/// # Safety
/// `ptr` is a handle of a live [`SlotHeap`].
pub unsafe fn slot<'a>(ptr: usize) -> &'a Slot {
    // SAFETY: the caller's handle, a slot's address.
    unsafe { &*(ptr as *const Slot) }
}

/// What the slot at handle `ptr` holds.
///
/// # Safety
/// As [`slot`].
pub unsafe fn read_slot(ptr: usize) -> Desc {
    // SAFETY: the caller's.
    unsafe { slot(ptr) }
        .desc
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Whether the slot at handle `ptr` holds a typed buffer view (a texel buffer descriptor),
/// which a shader that reads the slot as a raw buffer does not read as one.
///
/// # Safety
/// As [`slot`].
pub unsafe fn typed_buffer(ptr: usize) -> bool {
    // SAFETY: the caller's.
    let desc = unsafe { slot(ptr) }
        .desc
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    matches!(
        &*desc,
        Desc::View {
            view: View::Texel { .. } | View::UniformTexel(_) | View::StorageTexel(_),
            ..
        }
    )
}

/// Whether the slot at handle `ptr` is written by description ([`View::Image`],
/// [`View::Texel`]): a slot of a shader-visible heap, with descriptor heaps.
///
/// # Safety
/// As [`slot`].
pub unsafe fn described(ptr: usize) -> bool {
    // SAFETY: the caller's handle; its heap lives.
    unsafe { (*slot(ptr).heap).vk.as_ref() }.is_some_and(|h| h.writes_described())
}

/// Writes `desc` into the slot at handle `ptr`.
///
/// # Safety
/// As [`slot`].
pub unsafe fn write_slot(ptr: usize, desc: Desc) {
    // SAFETY: the caller's handle; its heap lives.
    unsafe {
        let s = slot(ptr);
        (*s.heap).write(s.index, desc);
    }
}

/// Copies `count` slots from handle `from` to handle `to` (D3D12's `CopyDescriptorsSimple`).
///
/// # Safety
/// Both ranges are slots of live heaps.
pub unsafe fn copy_slots(count: u32, to: usize, from: usize) {
    let step = INCREMENT as usize;
    // (in order, or backwards where the ranges overlap so that each is read first)
    let backwards = to > from && to < from + count as usize * step;
    for k in 0..count as usize {
        let i = if backwards { count as usize - 1 - k } else { k };
        // SAFETY: the caller's handles, of live heaps.
        unsafe { write_slot(to + i * step, read_slot(from + i * step)) };
    }
}
