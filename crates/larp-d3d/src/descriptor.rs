//! Descriptor heaps and views.
//!
//! A descriptor handle (CPU or GPU) is the address of its slot here ([`Slot`]): what was made
//! in the slot, kept on the processor side, and the slot's heap and place, so that a handle is
//! read without a lookup. A shader-visible heap also writes each slot to its Vulkan descriptor
//! set (`larp_vk::DescriptorHeaps`), which the translated programs index directly; tables of
//! the layer's own programs are pushed from the slots when a draw or dispatch is recorded
//! ([`crate::list`]).
//!
//! The Vulkan views a description makes are kept by the resource, one per description, so a
//! view made again each frame makes nothing new.

#![allow(non_snake_case)]

use std::sync::{Arc, Mutex};

use larp_vk::vk;

use crate::com::*;
use crate::device::Device;
use crate::own::*;
use crate::resource::Resource;
use crate::types::*;

/// A Vulkan object a view made, kept by its resource.
#[derive(Clone)]
pub enum Kept {
    Image(Arc<larp_vk::ImageView>),
    Buffer(Arc<larp_vk::BufferView>),
    Structure(Arc<larp_vk::Structure>),
}

/// What a slot holds.
#[derive(Clone, Default)]
pub enum Desc {
    #[default]
    Empty,
    /// A shader-resource or unordered-access view, as the heap holds it, and the Vulkan object
    /// behind it.
    View {
        view: larp_vk::View,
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
        view: Arc<larp_vk::ImageView>,
        read_only: bool,
    },
}

/// A slot: what a descriptor handle points at.
#[repr(C)]
pub struct Slot {
    pub(crate) heap: *const Heap,
    pub(crate) index: u32,
    pub(crate) desc: Mutex<Desc>,
}

// SAFETY: the heap pointer is read only while the heap lives (as D3D12's handles are).
unsafe impl Send for Slot {}
// SAFETY: as above.
unsafe impl Sync for Slot {}

/// The bytes from one slot to the next: `GetDescriptorHandleIncrementSize`.
pub const INCREMENT: u32 = size_of::<Slot>() as u32;

/// `ID3D12DescriptorHeap`.
pub struct Heap {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) desc: D3D12_DESCRIPTOR_HEAP_DESC,
    pub(crate) slots: Box<[Slot]>,
    /// A shader-visible heap's Vulkan sets.
    pub vk: Option<larp_vk::DescriptorHeaps>,
}

impl HasCommon for Heap {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl Heap {
    pub fn base(&self) -> usize {
        self.slots.as_ptr() as usize
    }

    pub fn is_sampler(&self) -> bool {
        self.desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
    }

    /// Writes slot `index` and, in a shader-visible heap, its Vulkan descriptor.
    pub(crate) fn write(&self, index: u32, desc: Desc) {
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
                    &larp_vk::View::Bytes {
                        buffer: *buffer,
                        address: *address,
                        offset: *offset,
                        range: *size,
                    },
                ),
                Desc::Sampler(s) => sets.write_sampler(index, *s),
                Desc::Empty => {
                    if !self.is_sampler() {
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

/// The slot a CPU handle points at.
///
/// # Safety
/// `handle` is a handle of a live heap of this crate's.
pub unsafe fn slot<'a>(ptr: usize) -> &'a Slot {
    // SAFETY: the caller's handle, a slot's address.
    unsafe { &*(ptr as *const Slot) }
}

/// What slot `ptr` holds.
///
/// # Safety
/// As [`slot`].
pub unsafe fn read(ptr: usize) -> Desc {
    // SAFETY: the caller's.
    unsafe { slot(ptr) }
        .desc
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Whether the slot of `handle` is written by description ([`larp_vk::View::Image`],
/// [`larp_vk::View::Texel`]): a slot of a shader-visible heap, with descriptor heaps.
///
/// # Safety
/// As [`slot`].
unsafe fn described(handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    // SAFETY: the caller's handle; its heap lives.
    unsafe { (*slot(handle.ptr).heap).vk.as_ref() }.is_some_and(|h| h.writes_described())
}

/// Writes `desc` into the slot of `handle`.
///
/// # Safety
/// As [`slot`].
unsafe fn write(handle: D3D12_CPU_DESCRIPTOR_HANDLE, desc: Desc) {
    // SAFETY: the caller's handle; its heap lives.
    unsafe {
        let s = slot(handle.ptr);
        (*s.heap).write(s.index, desc);
    }
}

impl ID3D12DescriptorHeap {
    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }

    pub unsafe fn GetDesc(&self) -> D3D12_DESCRIPTOR_HEAP_DESC {
        self.0.desc
    }

    pub unsafe fn GetCPUDescriptorHandleForHeapStart(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.0.base() }
    }

    pub unsafe fn GetGPUDescriptorHandleForHeapStart(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.0.base() as u64,
        }
    }
}

/// A Vulkan sampler's description from D3D12's.
pub(crate) fn sampler_desc(d: &D3D12_SAMPLER_DESC) -> larp_vk::SamplerDesc {
    larp_vk::SamplerDesc {
        filter: d.Filter.0 as u32,
        address: [
            d.AddressU.0 as u32,
            d.AddressV.0 as u32,
            d.AddressW.0 as u32,
        ],
        mip_lod_bias: d.MipLODBias,
        max_anisotropy: d.MaxAnisotropy,
        comparison: d.ComparisonFunc.0 as u32,
        border: d.BorderColor,
        min_lod: d.MinLOD,
        max_lod: d.MaxLOD,
    }
}

/// A static sampler's description as a sampler's.
pub(crate) fn static_sampler_desc(s: &D3D12_STATIC_SAMPLER_DESC) -> larp_vk::SamplerDesc {
    let border = match s.BorderColor.0 {
        1 | 3 => [0.0, 0.0, 0.0, 1.0],
        2 | 4 => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0; 4],
    };
    larp_vk::SamplerDesc {
        filter: s.Filter.0 as u32,
        address: [
            s.AddressU.0 as u32,
            s.AddressV.0 as u32,
            s.AddressW.0 as u32,
        ],
        mip_lod_bias: s.MipLODBias,
        max_anisotropy: s.MaxAnisotropy,
        comparison: s.ComparisonFunc.0 as u32,
        border,
        min_lod: s.MinLOD,
        max_lod: s.MaxLOD,
    }
}

/// Views a buffer keeps before those no slot holds are retired.
const FEWEST_RETIRED: usize = 256;

/// What a resource keeps its views by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ViewKey {
    Texture(TexView),
    Buffer(vk::Format, u64, u64, bool),
    Structure(u64, bool),
}

use larp_vk::TexView;

impl Resource {
    /// The Vulkan view of `v`, made once.
    fn image_view(&self, v: TexView) -> Result<Arc<larp_vk::ImageView>> {
        let key = ViewKey::Texture(v);
        let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Kept::Image(i)) = views.get(&key) {
            return Ok(i.clone());
        }
        let texture = self
            .texture()
            .ok_or_else(|| invalid("a texture view of a buffer"))?;
        let view = larp_vk::ImageView::new(texture, v.resolve(texture), v.used);
        let view = Arc::new(self.device.check(view)?);
        views.insert(key, Kept::Image(view.clone()));
        Ok(view)
    }

    /// The typed view of bytes `offset..offset + range` as `format`, made once.
    fn buffer_view(
        &self,
        format: vk::Format,
        offset: u64,
        range: u64,
        storage: bool,
    ) -> Result<Arc<larp_vk::BufferView>> {
        let key = ViewKey::Buffer(format, offset, range, storage);
        let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Kept::Buffer(b)) = views.get(&key) {
            return Ok(b.clone());
        }
        let buffer = self
            .buffer()
            .ok_or_else(|| invalid("a buffer view of a texture"))?;
        let view = Arc::new(self.device.check(larp_vk::BufferView::new(
            buffer, format, offset, range, storage,
        ))?);
        views.insert(key, Kept::Buffer(view.clone()));
        // A buffer viewed at ever new places (a ring of the title's) would keep every view made:
        // those no slot (or list) holds are retired whenever the views reach twice those held.
        use std::sync::atomic::Ordering::Relaxed;
        if views.len() >= self.retire_at.load(Relaxed).max(FEWEST_RETIRED) {
            let unheld: Vec<ViewKey> = views
                .iter()
                .filter(|(_, k)| matches!(k, Kept::Buffer(b) if Arc::strong_count(b) == 1))
                .map(|(key, _)| *key)
                .collect();
            let retired = unheld
                .iter()
                .filter_map(|key| match views.remove(key) {
                    Some(Kept::Buffer(b)) => Some(b),
                    _ => None,
                })
                .collect();
            self.retire_at.store(views.len() * 2, Relaxed);
            drop(views);
            self.device.retire(retired);
        }
        Ok(view)
    }

    /// The ray-tracing structure made at `offset` of this buffer, of either level.
    pub(crate) fn existing_structure(&self, offset: u64) -> Option<Arc<larp_vk::Structure>> {
        let views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        [true, false]
            .iter()
            .find_map(|&top| match views.get(&ViewKey::Structure(offset, top)) {
                Some(Kept::Structure(s)) => Some(s.clone()),
                _ => None,
            })
    }

    /// The ray-tracing structure at `offset` of this buffer, made once.
    pub(crate) fn structure(
        &self,
        offset: u64,
        level: larp_vk::Level,
    ) -> Result<Arc<larp_vk::Structure>> {
        let key = ViewKey::Structure(offset, matches!(level, larp_vk::Level::Top));
        let mut views = self.views.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Kept::Structure(s)) = views.get(&key) {
            return Ok(s.clone());
        }
        let buffer = self
            .buffer()
            .ok_or_else(|| invalid("a ray-tracing structure in a texture"))?;
        let size = buffer.size.saturating_sub(offset);
        let s = Arc::new(
            self.device
                .check(larp_vk::Structure::new(buffer, offset, size, level))?,
        );
        views.insert(key, Kept::Structure(s.clone()));
        Ok(s)
    }
}

/// The resource of a parameter, as a resource.
fn resource_of<P: Param<ID3D12Resource>>(p: &P) -> Option<&Shared<Resource>> {
    p.param().map(|r| &r.0)
}

/// The view type of a texture's whole: what a null description gives.
fn whole_dim(r: &Resource) -> vk::ImageViewType {
    let (_, layers) = r.mips_layers();
    match (r.desc.Dimension, layers > 1) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, false) => vk::ImageViewType::TYPE_1D,
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, true) => vk::ImageViewType::TYPE_1D_ARRAY,
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, _) => vk::ImageViewType::TYPE_3D,
        (_, false) => vk::ImageViewType::TYPE_2D,
        (_, true) => vk::ImageViewType::TYPE_2D_ARRAY,
    }
}

/// A buffer's view by element: bytes and the Vulkan format of a typed one.
fn buffer_elements(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
) -> Result<(u64, u64, Option<vk::Format>)> {
    if raw {
        return Ok((first * 4, u64::from(count) * 4, None));
    }
    if stride > 0 {
        return Ok((
            first * u64::from(stride),
            u64::from(count) * u64::from(stride),
            None,
        ));
    }
    let f = larp_vk::format::resource(format.0 as u32)
        .ok_or_else(|| invalid(format!("a buffer view of DXGI format {}", format.0)))?;
    let (bytes, _) = larp_vk::format::texel(f, vk::ImageAspectFlags::COLOR)
        .ok_or_else(|| invalid("a buffer view's format"))?;
    let bytes = u64::from(bytes);
    Ok((first * bytes, u64::from(count) * bytes, Some(f)))
}

impl ID3D12Device {
    pub unsafe fn CreateDescriptorHeap<T: Interface>(
        &self,
        desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    ) -> Result<T> {
        self.0.alive()?;
        // SAFETY: the caller's description.
        let desc = unsafe { *desc };
        let n = desc.NumDescriptors.max(1);
        let visible = desc
            .Flags
            .contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE);
        let vk = if visible {
            let sampler = desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
            let (views, samplers) = if sampler { (1, n) } else { (n, 1) };
            Some(
                self.0
                    .check(larp_vk::DescriptorHeaps::new(&self.0.vk, views, samplers))?,
            )
        } else {
            None
        };
        let mut heap = Arc::new(Heap {
            common: Common::default(),
            device: self.0.arc(),
            desc,
            slots: Box::new([]),
            vk,
        });
        let at: *const Heap = Arc::as_ptr(&heap);
        let slots: Box<[Slot]> = (0..n)
            .map(|index| Slot {
                heap: at,
                index,
                desc: Mutex::new(Desc::Empty),
            })
            .collect();
        Arc::get_mut(&mut heap).expect("just made").slots = slots;
        ID3D12DescriptorHeap(heap.into()).cast()
    }

    pub unsafe fn GetDescriptorHandleIncrementSize(
        &self,
        _kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) -> u32 {
        INCREMENT
    }

    pub unsafe fn CopyDescriptorsSimple(
        &self,
        count: u32,
        to: D3D12_CPU_DESCRIPTOR_HANDLE,
        from: D3D12_CPU_DESCRIPTOR_HANDLE,
        _kind: D3D12_DESCRIPTOR_HEAP_TYPE,
    ) {
        let step = INCREMENT as usize;
        // (in order, or backwards where the ranges overlap so that each is read first)
        let backwards = to.ptr > from.ptr && to.ptr < from.ptr + count as usize * step;
        for k in 0..count as usize {
            let i = if backwards { count as usize - 1 - k } else { k };
            // SAFETY: the caller's handles, of live heaps.
            unsafe {
                let d = read(from.ptr + i * step);
                write(
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: to.ptr + i * step,
                    },
                    d,
                );
            }
        }
    }

    pub unsafe fn CreateSampler(
        &self,
        desc: *const D3D12_SAMPLER_DESC,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller's description.
        let d = sampler_desc(unsafe { &*desc });
        match self.0.static_sampler(&d) {
            // SAFETY: the caller's handle.
            Ok(s) => unsafe { write(at, Desc::Sampler(s)) },
            Err(e) => tracing::warn!(error = %e, "CreateSampler: refused"),
        }
    }

    pub unsafe fn CreateConstantBufferView(
        &self,
        desc: Option<*const D3D12_CONSTANT_BUFFER_VIEW_DESC>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller's description.
        let made = desc.map(|d| unsafe { *d }).and_then(|d| {
            let (r, offset) = self.0.buffer_at(d.BufferLocation)?;
            let b = r.buffer()?;
            Some(Desc::Cbv {
                buffer: b.raw,
                address: b.address,
                offset,
                size: u64::from(d.SizeInBytes).min(b.size - offset),
            })
        });
        // SAFETY: the caller's handle.
        unsafe { write(at, made.unwrap_or_default()) };
    }

    pub unsafe fn CreateShaderResourceView<P: Param<ID3D12Resource>>(
        &self,
        resource: P,
        desc: Option<*const D3D12_SHADER_RESOURCE_VIEW_DESC>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        // SAFETY: the caller's description.
        let desc = desc.map(|d| unsafe { *d });
        // SAFETY: the caller's handle.
        let described = unsafe { described(at) };
        let made = self.srv(resource_of(&resource), desc.as_ref(), described);
        let d = match made {
            Ok(d) => d,
            Err(e) => {
                tracing::warn!(error = %e, "CreateShaderResourceView: refused, a null view made");
                null_view(false)
            }
        };
        // SAFETY: the caller's handle.
        unsafe { write(at, d) };
    }

    fn srv(
        &self,
        r: Option<&Shared<Resource>>,
        desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
        described: bool,
    ) -> Result<Desc> {
        if let Some(d) = desc
            && d.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
        {
            // SAFETY: the dimension names the member.
            let location = unsafe { d.Anonymous.RaytracingAccelerationStructure.Location };
            let Some((r, offset)) = self.0.buffer_at(location) else {
                return Ok(null_view(false));
            };
            let s = r.structure(offset, larp_vk::Level::Top)?;
            return Ok(Desc::View {
                view: larp_vk::View::Structure(s.clone()),
                uav: false,
                kept: Some(Kept::Structure(s)),
            });
        }
        let Some(r) = r else {
            return Ok(null_view(false));
        };
        if let Some(b) = r.buffer() {
            let Some(d) = desc else {
                return Ok(Desc::View {
                    view: larp_vk::View::Bytes {
                        buffer: b.raw,
                        address: b.address,
                        offset: 0,
                        range: b.size,
                    },
                    uav: false,
                    kept: None,
                });
            };
            // SAFETY: a buffer's view.
            let v = unsafe { d.Anonymous.Buffer };
            let raw = v.Flags.contains(D3D12_BUFFER_SRV_FLAG_RAW);
            let (offset, range, typed) = buffer_elements(
                d.Format,
                v.FirstElement,
                v.NumElements,
                v.StructureByteStride,
                raw,
            )?;
            let range = range.min(b.size.saturating_sub(offset));
            return Ok(match typed {
                None => Desc::View {
                    view: larp_vk::View::Bytes {
                        buffer: b.raw,
                        address: b.address,
                        offset,
                        range,
                    },
                    uav: false,
                    kept: None,
                },
                Some(f) => texel(r, b, f, offset, range, false, described)?,
            });
        }
        let v = match desc {
            None => TexView {
                format: 0,
                dim: whole_dim(r),
                mips: (0, u32::MAX),
                layers: (0, u32::MAX),
                mapping: larp_vk::IDENTITY_MAPPING,
                used: larp_vk::ViewUse::Sampled,
            },
            Some(d) => {
                let mapping = d.Shader4ComponentMapping;
                let f = d.Format.0 as u32;
                // SAFETY: each arm reads the member its dimension names.
                let (dim, mips, layers) = unsafe {
                    let a = &d.Anonymous;
                    match d.ViewDimension {
                        D3D12_SRV_DIMENSION_TEXTURE1D => (
                            vk::ImageViewType::TYPE_1D,
                            (a.Texture1D.MostDetailedMip, a.Texture1D.MipLevels),
                            (0, 1),
                        ),
                        D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                            let t = a.Texture1DArray;
                            (
                                vk::ImageViewType::TYPE_1D_ARRAY,
                                (t.MostDetailedMip, t.MipLevels),
                                (t.FirstArraySlice, t.ArraySize),
                            )
                        }
                        D3D12_SRV_DIMENSION_TEXTURE2D => (
                            vk::ImageViewType::TYPE_2D,
                            (a.Texture2D.MostDetailedMip, a.Texture2D.MipLevels),
                            (0, 1),
                        ),
                        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                            let t = a.Texture2DArray;
                            (
                                vk::ImageViewType::TYPE_2D_ARRAY,
                                (t.MostDetailedMip, t.MipLevels),
                                (t.FirstArraySlice, t.ArraySize),
                            )
                        }
                        D3D12_SRV_DIMENSION_TEXTURE2DMS => {
                            (vk::ImageViewType::TYPE_2D, (0, 1), (0, 1))
                        }
                        D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                            let t = a.Texture2DMSArray;
                            (
                                vk::ImageViewType::TYPE_2D_ARRAY,
                                (0, 1),
                                (t.FirstArraySlice, t.ArraySize),
                            )
                        }
                        D3D12_SRV_DIMENSION_TEXTURE3D => (
                            vk::ImageViewType::TYPE_3D,
                            (a.Texture3D.MostDetailedMip, a.Texture3D.MipLevels),
                            (0, 1),
                        ),
                        D3D12_SRV_DIMENSION_TEXTURECUBE => (
                            vk::ImageViewType::CUBE,
                            (a.TextureCube.MostDetailedMip, a.TextureCube.MipLevels),
                            (0, 6),
                        ),
                        D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                            let t = a.TextureCubeArray;
                            (
                                vk::ImageViewType::CUBE_ARRAY,
                                (t.MostDetailedMip, t.MipLevels),
                                (t.First2DArrayFace, t.NumCubes.saturating_mul(6)),
                            )
                        }
                        other => return Err(invalid(format!("an SRV of dimension {}", other.0))),
                    }
                };
                TexView {
                    format: f,
                    dim,
                    mips,
                    layers,
                    mapping,
                    used: larp_vk::ViewUse::Sampled,
                }
            }
        };
        texture(r, &v, described)
    }

    pub unsafe fn CreateUnorderedAccessView<P: Param<ID3D12Resource>, Q: Param<ID3D12Resource>>(
        &self,
        resource: P,
        counter: Q,
        desc: Option<*const D3D12_UNORDERED_ACCESS_VIEW_DESC>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        if counter.param().is_some() {
            tracing::warn!("CreateUnorderedAccessView: a counter resource is not made on Vulkan");
        }
        // SAFETY: the caller's description.
        let desc = desc.map(|d| unsafe { *d });
        // SAFETY: the caller's handle.
        let described = unsafe { described(at) };
        let d = match self.uav(resource_of(&resource), desc.as_ref(), described) {
            Ok(d) => d,
            Err(e) => {
                tracing::warn!(error = %e, "CreateUnorderedAccessView: refused, a null view made");
                null_view(true)
            }
        };
        // SAFETY: the caller's handle.
        unsafe { write(at, d) };
    }

    fn uav(
        &self,
        r: Option<&Shared<Resource>>,
        desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
        described: bool,
    ) -> Result<Desc> {
        let Some(r) = r else {
            return Ok(null_view(true));
        };
        if let Some(b) = r.buffer() {
            let Some(d) = desc else {
                return Ok(Desc::View {
                    view: larp_vk::View::Bytes {
                        buffer: b.raw,
                        address: b.address,
                        offset: 0,
                        range: b.size,
                    },
                    uav: true,
                    kept: None,
                });
            };
            // SAFETY: a buffer's view.
            let v = unsafe { d.Anonymous.Buffer };
            let raw = v.Flags.contains(D3D12_BUFFER_UAV_FLAG_RAW);
            let (offset, range, typed) = buffer_elements(
                d.Format,
                v.FirstElement,
                v.NumElements,
                v.StructureByteStride,
                raw,
            )?;
            let range = range.min(b.size.saturating_sub(offset));
            return Ok(match typed {
                None => Desc::View {
                    view: larp_vk::View::Bytes {
                        buffer: b.raw,
                        address: b.address,
                        offset,
                        range,
                    },
                    uav: true,
                    kept: None,
                },
                Some(f) => texel(r, b, f, offset, range, true, described)?,
            });
        }
        let v = match desc {
            None => TexView {
                format: 0,
                dim: whole_dim(r),
                mips: (0, 1),
                layers: (0, u32::MAX),
                mapping: larp_vk::IDENTITY_MAPPING,
                used: larp_vk::ViewUse::Storage,
            },
            Some(d) => {
                // SAFETY: each arm reads the member its dimension names.
                let (dim, mip, layers) = unsafe {
                    let a = &d.Anonymous;
                    match d.ViewDimension {
                        D3D12_UAV_DIMENSION_TEXTURE1D => {
                            (vk::ImageViewType::TYPE_1D, a.Texture1D.MipSlice, (0, 1))
                        }
                        D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                            let t = a.Texture1DArray;
                            (
                                vk::ImageViewType::TYPE_1D_ARRAY,
                                t.MipSlice,
                                (t.FirstArraySlice, t.ArraySize),
                            )
                        }
                        D3D12_UAV_DIMENSION_TEXTURE2D => {
                            (vk::ImageViewType::TYPE_2D, a.Texture2D.MipSlice, (0, 1))
                        }
                        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                            let t = a.Texture2DArray;
                            (
                                vk::ImageViewType::TYPE_2D_ARRAY,
                                t.MipSlice,
                                (t.FirstArraySlice, t.ArraySize),
                            )
                        }
                        D3D12_UAV_DIMENSION_TEXTURE3D => {
                            // (a storage view of a 3D image is of all its slices)
                            (vk::ImageViewType::TYPE_3D, a.Texture3D.MipSlice, (0, 1))
                        }
                        other => return Err(invalid(format!("a UAV of dimension {}", other.0))),
                    }
                };
                TexView {
                    format: d.Format.0 as u32,
                    dim,
                    mips: (mip, 1),
                    layers,
                    mapping: larp_vk::IDENTITY_MAPPING,
                    used: larp_vk::ViewUse::Storage,
                }
            }
        };
        texture(r, &v, described)
    }

    pub unsafe fn CreateRenderTargetView<P: Param<ID3D12Resource>>(
        &self,
        resource: P,
        desc: Option<*const D3D12_RENDER_TARGET_VIEW_DESC>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let Some(r) = resource_of(&resource) else {
            // SAFETY: the caller's handle.
            unsafe { write(at, Desc::Empty) };
            return;
        };
        // SAFETY: the caller's description; each arm reads the member its dimension names.
        let v = match desc.map(|d| unsafe { *d }) {
            None => Ok(TexView {
                format: 0,
                dim: whole_dim(r),
                mips: (0, 1),
                layers: (0, u32::MAX),
                mapping: 0,
                used: larp_vk::ViewUse::Target,
            }),
            Some(d) => unsafe {
                let a = &d.Anonymous;
                let (dim, mip, layers) = match d.ViewDimension {
                    D3D12_RTV_DIMENSION_TEXTURE2D => {
                        (vk::ImageViewType::TYPE_2D, a.Texture2D.MipSlice, (0, 1))
                    }
                    D3D12_RTV_DIMENSION_TEXTURE2DMS => (vk::ImageViewType::TYPE_2D, 0, (0, 1)),
                    D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                        let t = a.Texture2DArray;
                        (
                            vk::ImageViewType::TYPE_2D_ARRAY,
                            t.MipSlice,
                            (t.FirstArraySlice, t.ArraySize),
                        )
                    }
                    D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                        let t = a.Texture2DMSArray;
                        (
                            vk::ImageViewType::TYPE_2D_ARRAY,
                            0,
                            (t.FirstArraySlice, t.ArraySize),
                        )
                    }
                    D3D12_RTV_DIMENSION_TEXTURE3D => {
                        let t = a.Texture3D;
                        (
                            vk::ImageViewType::TYPE_2D_ARRAY,
                            t.MipSlice,
                            (t.FirstWSlice, t.WSize),
                        )
                    }
                    D3D12_RTV_DIMENSION_TEXTURE1D => {
                        (vk::ImageViewType::TYPE_1D, a.Texture1D.MipSlice, (0, 1))
                    }
                    other => {
                        tracing::warn!("CreateRenderTargetView of dimension {}: refused", other.0);
                        return;
                    }
                };
                Ok::<_, Error>(TexView {
                    format: d.Format.0 as u32,
                    dim,
                    mips: (mip, 1),
                    layers,
                    mapping: 0,
                    used: larp_vk::ViewUse::Target,
                })
            },
        };
        let made = v.and_then(|v| r.image_view(v));
        match made {
            // SAFETY: the caller's handle.
            Ok(view) => unsafe {
                write(
                    at,
                    Desc::Target {
                        view,
                        read_only: false,
                    },
                )
            },
            Err(e) => tracing::warn!(error = %e, "CreateRenderTargetView: refused"),
        }
    }

    pub unsafe fn CreateDepthStencilView<P: Param<ID3D12Resource>>(
        &self,
        resource: P,
        desc: Option<*const D3D12_DEPTH_STENCIL_VIEW_DESC>,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
        let Some(r) = resource_of(&resource) else {
            // SAFETY: the caller's handle.
            unsafe { write(at, Desc::Empty) };
            return;
        };
        // SAFETY: the caller's description.
        let desc = desc.map(|d| unsafe { *d });
        let read_only = desc.is_some_and(|d| d.Flags.0 & 3 != 0);
        // SAFETY: each arm reads the member its dimension names.
        let v = match desc {
            None => TexView {
                format: 0,
                dim: whole_dim(r),
                mips: (0, 1),
                layers: (0, u32::MAX),
                mapping: 0,
                used: larp_vk::ViewUse::Depth,
            },
            Some(d) => unsafe {
                let a = &d.Anonymous;
                let (dim, mip, layers) = match d.ViewDimension {
                    D3D12_DSV_DIMENSION_TEXTURE2D => {
                        (vk::ImageViewType::TYPE_2D, a.Texture2D.MipSlice, (0, 1))
                    }
                    D3D12_DSV_DIMENSION_TEXTURE2DMS => (vk::ImageViewType::TYPE_2D, 0, (0, 1)),
                    D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                        let t = a.Texture2DArray;
                        (
                            vk::ImageViewType::TYPE_2D_ARRAY,
                            t.MipSlice,
                            (t.FirstArraySlice, t.ArraySize),
                        )
                    }
                    D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                        let t = a.Texture2DMSArray;
                        (
                            vk::ImageViewType::TYPE_2D_ARRAY,
                            0,
                            (t.FirstArraySlice, t.ArraySize),
                        )
                    }
                    other => {
                        tracing::warn!("CreateDepthStencilView of dimension {}: refused", other.0);
                        return;
                    }
                };
                TexView {
                    format: d.Format.0 as u32,
                    dim,
                    mips: (mip, 1),
                    layers,
                    mapping: 0,
                    used: larp_vk::ViewUse::Depth,
                }
            },
        };
        match r.image_view(v) {
            // SAFETY: the caller's handle.
            Ok(view) => unsafe { write(at, Desc::Target { view, read_only }) },
            Err(e) => tracing::warn!(error = %e, "CreateDepthStencilView: refused"),
        }
    }
}

/// A null view: reads zeros, writes go nowhere.
/// A texture view of `r` as `v` says: by description where the slot is written so
/// (`described`), else the view the resource made once.
fn texture(r: &Resource, v: &TexView, described: bool) -> Result<Desc> {
    let uav = v.used == larp_vk::ViewUse::Storage;
    if described {
        let texture = r
            .texture()
            .ok_or_else(|| invalid("a texture view of a buffer"))?;
        return Ok(Desc::View {
            view: r
                .device
                .check(larp_vk::View::image(texture, v.resolve(texture), uav))?,
            uav,
            kept: None,
        });
    }
    let view = r.image_view(*v)?;
    Ok(Desc::View {
        view: if uav {
            larp_vk::View::Storage(view.clone())
        } else {
            larp_vk::View::Sampled(view.clone())
        },
        uav,
        kept: Some(Kept::Image(view)),
    })
}

/// A typed view of bytes `offset..offset + range` of buffer `b` (of `r`) as `format`: by
/// description where the slot is written so (`described`), else the view the resource made
/// once.
fn texel(
    r: &Resource,
    b: &larp_vk::Buffer,
    format: vk::Format,
    offset: u64,
    range: u64,
    storage: bool,
    described: bool,
) -> Result<Desc> {
    if described {
        return Ok(Desc::View {
            view: larp_vk::View::Texel {
                format,
                address: b.address + offset,
                range,
                storage,
            },
            uav: storage,
            kept: None,
        });
    }
    let view = r.buffer_view(format, offset, range, storage)?;
    Ok(Desc::View {
        view: if storage {
            larp_vk::View::StorageTexel(view.clone())
        } else {
            larp_vk::View::UniformTexel(view.clone())
        },
        uav: storage,
        kept: Some(Kept::Buffer(view)),
    })
}

/// A texture view of `resource` as `view` says, written straight into the slot of `at`: the
/// way for a caller that has the view as Vulkan sees it, with no D3D12 view description. In a
/// shader-visible heap with descriptor heaps it is encoded from its description, and no Vulkan
/// view is made or kept; otherwise the resource makes the view once. A view the texture cannot
/// have is refused, and the slot left as it was.
///
/// # Safety
/// `at` is a handle of a live heap of this crate's.
pub unsafe fn write_texture(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    resource: &ID3D12Resource,
    view: &TexView,
) -> Result<()> {
    // SAFETY: the caller's handle.
    let d = texture(&resource.0, view, unsafe { described(at) })?;
    // SAFETY: as above.
    unsafe { write(at, d) };
    Ok(())
}

/// A view of bytes `offset..offset + range` of buffer `resource`, written straight into the
/// slot of `at`: typed as `format`, or raw or structured (`None`); read, or written
/// (`storage`). As [`write_texture`].
///
/// # Safety
/// As [`write_texture`].
pub unsafe fn write_buffer(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    resource: &ID3D12Resource,
    format: Option<vk::Format>,
    offset: u64,
    range: u64,
    storage: bool,
) -> Result<()> {
    let r = &resource.0;
    let b = r
        .buffer()
        .ok_or_else(|| invalid("a buffer view of a texture"))?;
    let range = range.min(b.size.saturating_sub(offset));
    let d = match format {
        // SAFETY: the caller's handle.
        Some(f) => texel(r, b, f, offset, range, storage, unsafe { described(at) })?,
        None => Desc::View {
            view: larp_vk::View::Bytes {
                buffer: b.raw,
                address: b.address,
                offset,
                range,
            },
            uav: storage,
            kept: None,
        },
    };
    // SAFETY: the caller's handle.
    unsafe { write(at, d) };
    Ok(())
}

fn null_view(uav: bool) -> Desc {
    Desc::View {
        view: larp_vk::View::Null,
        uav,
        kept: None,
    }
}
