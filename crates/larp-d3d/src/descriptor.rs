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

pub use larp_vk::{Desc, Kept};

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

    /// The address past its last slot.
    pub fn end(&self) -> usize {
        self.base() + self.slots.len() * INCREMENT as usize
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
pub unsafe fn described(handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    // SAFETY: the caller's handle; its heap lives.
    unsafe { (*slot(handle.ptr).heap).vk.as_ref() }.is_some_and(|h| h.writes_described())
}

/// Writes `desc` into the slot of `handle`.
///
/// # Safety
/// As [`slot`].
pub unsafe fn write(handle: D3D12_CPU_DESCRIPTOR_HANDLE, desc: Desc) {
    // SAFETY: the caller's handle; its heap lives.
    unsafe {
        let s = slot(handle.ptr);
        (*s.heap).write(s.index, desc);
    }
}

impl ID3D12DescriptorHeap {
    /// Not D3D12's: the heap (its Vulkan sets, its slots' addresses).
    pub fn native(&self) -> &Heap {
        &self.0
    }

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
pub fn sampler_desc(d: &D3D12_SAMPLER_DESC) -> larp_vk::SamplerDesc {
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

use larp_vk::TexView;

/// The resource of a parameter, as a resource.
fn resource_of<P: Param<ID3D12Resource>>(p: &P) -> Option<&Shared<Resource>> {
    p.param().map(|r| &r.0)
}

/// The view of all of `r` for `used` (what a null description gives).
fn whole(r: &Resource, used: larp_vk::ViewUse) -> Result<TexView> {
    r.native
        .whole(used)
        .ok_or_else(|| invalid("a texture view of a buffer"))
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
                Desc::null(false)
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
                return Ok(Desc::null(false));
            };
            let s = self.0.check(r.structure(offset, larp_vk::Level::Top))?;
            return Ok(Desc::structure(s));
        }
        let Some(r) = r else {
            return Ok(Desc::null(false));
        };
        if let Some(b) = r.buffer() {
            let Some(d) = desc else {
                return Ok(Desc::bytes(b, 0, b.size, false));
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
            return self
                .0
                .check(r.native.buffer_desc(typed, offset, range, false, described));
        }
        let v = match desc {
            None => whole(r, larp_vk::ViewUse::Sampled)?,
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
        self.0.check(r.native.texture_desc(&v, described))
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
                Desc::null(true)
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
            return Ok(Desc::null(true));
        };
        if let Some(b) = r.buffer() {
            let Some(d) = desc else {
                return Ok(Desc::bytes(b, 0, b.size, true));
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
            return self
                .0
                .check(r.native.buffer_desc(typed, offset, range, true, described));
        }
        let v = match desc {
            None => whole(r, larp_vk::ViewUse::Storage)?,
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
        self.0.check(r.native.texture_desc(&v, described))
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
            None => whole(r, larp_vk::ViewUse::Target),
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
        let made = v.and_then(|v| self.0.check(r.native.image_view(v)));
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
            None => match whole(r, larp_vk::ViewUse::Depth) {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!(error = %e, "CreateDepthStencilView: refused");
                    return;
                }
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
        match self.0.check(r.native.image_view(v)) {
            // SAFETY: the caller's handle.
            Ok(view) => unsafe { write(at, Desc::Target { view, read_only }) },
            Err(e) => tracing::warn!(error = %e, "CreateDepthStencilView: refused"),
        }
    }
}
