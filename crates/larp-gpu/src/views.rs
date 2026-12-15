//! The layer's descriptors, written into slots of its heaps from the Vulkan resources
//! (`larp_vk::Resource`) and views as `larp-vk` takes them: no D3D12 view description is made
//! or read. The slots are `larp-vk`'s ([`larp_vk::SlotHeap`]).

use crate::d3d12::{D3D12_CPU_DESCRIPTOR_HANDLE};
use larp_vk::{Desc, TexView, ViewUse, vk};

/// Writes `desc` into the slot `at`.
fn put(at: D3D12_CPU_DESCRIPTOR_HANDLE, desc: Desc) {
    // SAFETY: the layer's handles are slots of its live heaps.
    unsafe { larp_vk::write_slot(at.ptr, desc) };
}

/// Whether the slot `at` is written by description (no Vulkan view made).
fn described(at: D3D12_CPU_DESCRIPTOR_HANDLE) -> bool {
    // SAFETY: as [`put`].
    unsafe { larp_vk::described(at.ptr) }
}

/// `made` into the slot `at`, or (refused, `what` saying what it was) a null view; whether it
/// was made.
fn put_made(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    made: larp_vk::Result<Desc>,
    uav: bool,
    what: &'static str,
) -> bool {
    match made {
        Ok(d) => {
            put(at, d);
            true
        }
        Err(e) => {
            tracing::warn!(what, error = %e, "a view: refused, a null view made");
            put(at, Desc::null(uav));
            false
        }
    }
}

/// The texture view `v` of `texture` (sampled or storage).
pub(crate) fn texture(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    texture: &crate::res::Res,
    v: &TexView,
) -> bool {
    let uav = v.used == ViewUse::Storage;
    put_made(
        at,
        texture.texture_desc(v, described(at)),
        uav,
        "a texture view",
    )
}

/// All of `texture` for `used` (sampled: every mip; storage: the first).
pub(crate) fn whole(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    texture: &crate::res::Res,
    used: ViewUse,
) -> bool {
    let native = texture;
    let made = native
        .whole(used)
        .ok_or_else(|| larp_vk::Error::Other("a texture view of a buffer".to_owned()))
        .and_then(|v| native.texture_desc(&v, described(at)));
    put_made(at, made, used == ViewUse::Storage, "a texture view")
}

/// A texture view of `texture` with `format` (DXGI, 0 for its own), `dim`, mips and layers
/// from the first, used as `used`.
pub(crate) fn tex(
    format: u32,
    dim: vk::ImageViewType,
    mips: (u32, u32),
    layers: (u32, u32),
    used: ViewUse,
) -> TexView {
    TexView {
        format,
        dim,
        mips,
        layers,
        mapping: if used == ViewUse::Sampled {
            larp_vk::IDENTITY_MAPPING
        } else {
            0
        },
        used,
        min_lod: 0,
    }
}

/// Bytes `offset..offset + range` of `buffer`: typed as `format`, or raw or structured
/// (`None`); read, or written (`storage`).
pub(crate) fn buffer(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    buffer: &crate::res::Res,
    format: Option<vk::Format>,
    offset: u64,
    range: u64,
    storage: bool,
) -> bool {
    let made = buffer
        
        .buffer_desc(format, offset, range, storage, described(at));
    put_made(at, made, storage, "a buffer view")
}

/// The ray-tracing structure (top level) at GPU address `address`; a null view where no
/// buffer holds it.
pub(crate) fn structure(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    device: &larp_vk::Device,
    address: u64,
) -> bool {
    let Some((r, offset)) = device.buffer_at(address) else {
        put(at, Desc::null(false));
        return false;
    };
    put_made(
        at,
        r.structure(offset, larp_vk::Level::Top)
            .map(Desc::structure),
        false,
        "a structure view",
    )
}

/// `size` bytes of constants at GPU address `address`; empty where no buffer holds it.
pub(crate) fn constants(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    device: &larp_vk::Device,
    address: u64,
    size: u64,
) {
    let made = device
        .buffer_at(address)
        .and_then(|(r, offset)| Some(Desc::constants(r.buffer()?, offset, size)));
    put(at, made.unwrap_or_default());
}

/// A null view: reads zeros, writes go nowhere.
pub(crate) fn null(at: D3D12_CPU_DESCRIPTOR_HANDLE, uav: bool) {
    put(at, Desc::null(uav));
}

/// A null view in the slot `at` of the kind shaders read it as (`larp_vk::View::NullOf`).
pub(crate) fn null_of(at: D3D12_CPU_DESCRIPTOR_HANDLE, kind: larp_vk::NullKind, uav: bool) {
    put(at, Desc::null_of(kind, uav));
}

/// A D3D12 sampler description as larp-vk's.
pub(crate) fn sampler_desc(d: &crate::d3d12::D3D12_SAMPLER_DESC) -> larp_vk::SamplerDesc {
    larp_vk::SamplerDesc {
        filter: d.Filter.0 as u32,
        address: [d.AddressU.0 as u32, d.AddressV.0 as u32, d.AddressW.0 as u32],
        mip_lod_bias: d.MipLODBias,
        max_anisotropy: d.MaxAnisotropy,
        comparison: d.ComparisonFunc.0 as u32,
        border: d.BorderColor,
        min_lod: d.MinLOD,
        max_lod: d.MaxLOD,
    }
}

/// The sampler `desc`.
pub(crate) fn sampler(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    device: &larp_vk::Device,
    desc: &larp_vk::SamplerDesc,
) {
    match device.sampler(desc) {
        Ok(s) => put(at, Desc::Sampler(s)),
        Err(e) => tracing::warn!(error = %e, "a sampler: refused"),
    }
}

/// A render-target ([`ViewUse::Target`]) or depth-stencil view `v` of `texture` (all of it
/// with `None`: its first mip).
pub(crate) fn target(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    texture: &crate::res::Res,
    v: Option<TexView>,
    used: ViewUse,
    read_only: bool,
) -> bool {
    let native = texture;
    let v = v.or_else(|| native.whole(used));
    let made = v
        .ok_or_else(|| larp_vk::Error::Other("a target view of a buffer".to_owned()))
        .and_then(|v| native.target_desc(v, read_only));
    match made {
        Ok(d) => {
            put(at, d);
            true
        }
        Err(e) => {
            tracing::warn!(error = %e, "a target view: refused");
            false
        }
    }
}

/// Nothing in the slot `at` (a render-target slot without a texture).
pub(crate) fn empty(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    put(at, Desc::Empty);
}

/// A render-target view's description (the title's, or the layer's) as `larp-vk`'s; `None`
/// for a dimension the host does not draw into.
pub(crate) fn rtv_view(d: &crate::d3d12::D3D12_RENDER_TARGET_VIEW_DESC) -> Option<TexView> {
    use crate::d3d12::*;
    use vk::ImageViewType as T;
    // SAFETY: each arm reads the member its dimension names.
    let (dim, mip, layers) = unsafe {
        let a = &d.Anonymous;
        match d.ViewDimension {
            D3D12_RTV_DIMENSION_TEXTURE2D => (T::TYPE_2D, a.Texture2D.MipSlice, (0, 1)),
            D3D12_RTV_DIMENSION_TEXTURE2DMS => (T::TYPE_2D, 0, (0, 1)),
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                let t = a.Texture2DArray;
                (
                    T::TYPE_2D_ARRAY,
                    t.MipSlice,
                    (t.FirstArraySlice, t.ArraySize),
                )
            }
            D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = a.Texture2DMSArray;
                (T::TYPE_2D_ARRAY, 0, (t.FirstArraySlice, t.ArraySize))
            }
            D3D12_RTV_DIMENSION_TEXTURE3D => {
                let t = a.Texture3D;
                (T::TYPE_2D_ARRAY, t.MipSlice, (t.FirstWSlice, t.WSize))
            }
            D3D12_RTV_DIMENSION_TEXTURE1D => (T::TYPE_1D, a.Texture1D.MipSlice, (0, 1)),
            other => {
                tracing::warn!(
                    dimension = other.0,
                    "a render-target view's dimension: refused"
                );
                return None;
            }
        }
    };
    Some(tex(
        d.Format.0 as u32,
        dim,
        (mip, 1),
        layers,
        ViewUse::Target,
    ))
}

/// A depth-stencil view's description as `larp-vk`'s, and whether it is read only (depth or
/// stencil); `None` for a dimension the host does not draw into.
pub(crate) fn dsv_view(d: &crate::d3d12::D3D12_DEPTH_STENCIL_VIEW_DESC) -> Option<(TexView, bool)> {
    use crate::d3d12::*;
    use vk::ImageViewType as T;
    // SAFETY: each arm reads the member its dimension names.
    let (dim, mip, layers) = unsafe {
        let a = &d.Anonymous;
        match d.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE2D => (T::TYPE_2D, a.Texture2D.MipSlice, (0, 1)),
            D3D12_DSV_DIMENSION_TEXTURE2DMS => (T::TYPE_2D, 0, (0, 1)),
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                let t = a.Texture2DArray;
                (
                    T::TYPE_2D_ARRAY,
                    t.MipSlice,
                    (t.FirstArraySlice, t.ArraySize),
                )
            }
            D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = a.Texture2DMSArray;
                (T::TYPE_2D_ARRAY, 0, (t.FirstArraySlice, t.ArraySize))
            }
            other => {
                tracing::warn!(
                    dimension = other.0,
                    "a depth-stencil view's dimension: refused"
                );
                return None;
            }
        }
    };
    let read_only = d.Flags.0 & 3 != 0;
    Some((
        tex(d.Format.0 as u32, dim, (mip, 1), layers, ViewUse::Depth),
        read_only,
    ))
}
