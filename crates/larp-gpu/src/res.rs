//! Host resources: buffers and textures as Vulkan resources ([`larp_vk::Resource`]), made here
//! from D3D12 descriptions, which each keeps ([`D3d::d3d`]).

use std::sync::Arc;

use crate::d3d12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAGS};
use larp_vk::{HeapKind, Place, ResourceDesc};

use crate::hostmem::Pool;
use crate::parwaits::Made;

/// A host buffer or texture.
pub(crate) type Res = Arc<larp_vk::Resource>;

/// The resource's description as D3D12 has it.
pub(crate) trait D3d {
    fn d3d(&self) -> &D3D12_RESOURCE_DESC;
}

impl D3d for larp_vk::Resource {
    #[inline]
    fn d3d(&self) -> &D3D12_RESOURCE_DESC {
        as_d3d(&self.desc)
    }
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<ResourceDesc>() == size_of::<D3D12_RESOURCE_DESC>());
    assert!(align_of::<ResourceDesc>() == align_of::<D3D12_RESOURCE_DESC>());
    assert!(offset_of!(ResourceDesc, alignment) == offset_of!(D3D12_RESOURCE_DESC, Alignment));
    assert!(offset_of!(ResourceDesc, width) == offset_of!(D3D12_RESOURCE_DESC, Width));
    assert!(offset_of!(ResourceDesc, height) == offset_of!(D3D12_RESOURCE_DESC, Height));
    assert!(
        offset_of!(ResourceDesc, depth_or_array_size)
            == offset_of!(D3D12_RESOURCE_DESC, DepthOrArraySize)
    );
    assert!(offset_of!(ResourceDesc, mip_levels) == offset_of!(D3D12_RESOURCE_DESC, MipLevels));
    assert!(offset_of!(ResourceDesc, format) == offset_of!(D3D12_RESOURCE_DESC, Format));
    assert!(offset_of!(ResourceDesc, sample_count) == offset_of!(D3D12_RESOURCE_DESC, SampleDesc));
    assert!(offset_of!(ResourceDesc, layout) == offset_of!(D3D12_RESOURCE_DESC, Layout));
    assert!(offset_of!(ResourceDesc, flags) == offset_of!(D3D12_RESOURCE_DESC, Flags));
};

/// A description as D3D12 has it.
#[inline]
pub(crate) fn as_d3d(desc: &ResourceDesc) -> &D3D12_RESOURCE_DESC {
    // SAFETY: the same fields laid out alike (asserted below).
    unsafe { &*std::ptr::from_ref(desc).cast() }
}

#[inline]
pub(crate) fn vk(desc: &D3D12_RESOURCE_DESC) -> &ResourceDesc {
    // SAFETY: as in `as_d3d`.
    unsafe { &*std::ptr::from_ref(desc).cast() }
}

fn failed(e: larp_vk::Error) -> windows::core::Error {
    tracing::debug!(error = %e, "a host resource was not made");
    windows::core::Error::from_hresult(windows::core::HRESULT(0x8007_000E_u32 as i32)) // E_OUTOFMEMORY
}

/// `CreateCommittedResource`: `desc` in memory of its own of `kind`, counted into `pool`.
pub(crate) fn committed(
    device: &Arc<larp_vk::Device>,
    pool: Pool,
    kind: HeapKind,
    desc: &D3D12_RESOURCE_DESC,
) -> windows::core::Result<Res> {
    commit(device, pool, kind, vk(desc))
}

/// [`committed`] of a description as `larp-vk` has it.
pub(crate) fn commit(
    device: &Arc<larp_vk::Device>,
    pool: Pool,
    kind: HeapKind,
    desc: &ResourceDesc,
) -> windows::core::Result<Res> {
    let r = larp_vk::Resource::made(device.par_made(2), desc, Place::Committed(kind))
        .map_err(failed)?;
    crate::hostmem::committed(pool, kind, &r);
    Ok(r)
}

/// A committed buffer of `bytes` in memory of `kind`, counted into `pool`.
pub(crate) fn buffer(
    device: &Arc<larp_vk::Device>,
    pool: Pool,
    kind: HeapKind,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<Res> {
    commit(
        device,
        pool,
        kind,
        &ResourceDesc::buffer(bytes, flags.0 as u32),
    )
}

/// A heap of ours, with what goes with it (the account of its bytes, the view of the file
/// mapping it was opened from), held by every resource placed in it.
#[derive(Clone)]
pub(crate) struct Heap(Arc<(Arc<larp_vk::Heap>, Option<larp_vk::Keepsake>)>);

impl Heap {
    pub(crate) fn vk(&self) -> &Arc<larp_vk::Heap> {
        &self.0.0
    }

    /// Names it for debuggers, when names are on.
    pub(crate) fn name(&self, text: impl FnOnce() -> String) {
        if crate::host::names_on() {
            self.vk().device().set_name(self.vk().raw, &text());
        }
    }
}

/// `CreateHeap`: `bytes` of memory of `kind`, counted into `pool`.
pub(crate) fn heap(
    device: &Arc<larp_vk::Device>,
    pool: Pool,
    kind: HeapKind,
    bytes: u64,
) -> windows::core::Result<Heap> {
    let heap = larp_vk::Heap::new(device.par_made(5), kind, bytes.max(1)).map_err(failed)?;
    let account = crate::hostmem::heap(pool, kind, bytes);
    Ok(Heap(Arc::new((heap, Some(Box::new(account))))))
}

/// `OpenExistingHeapFromFileMapping`: the memory of file mapping `handle`, mapped here, as a
/// heap.
#[cfg(windows)]
pub(crate) fn open_mapping(
    device: &Arc<larp_vk::Device>,
    handle: usize,
) -> windows::core::Result<Heap> {
    use windows_sys::Win32::System::Memory::*;
    /// A view of a file mapping, unmapped when it goes.
    struct View(usize);
    impl Drop for View {
        fn drop(&mut self) {
            // SAFETY: the view `open_mapping` made.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.0 as *mut _,
                })
            };
        }
    }
    // SAFETY: the caller's live mapping; a view of all of it.
    let at = unsafe { MapViewOfFile(handle as *mut _, FILE_MAP_ALL_ACCESS, 0, 0, 0) }.Value;
    if at.is_null() {
        return Err(windows::core::Error::from_thread());
    }
    let view = View(at as usize);
    // SAFETY: plain old data, filled below.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a mapped address.
    if unsafe { VirtualQuery(at, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return Err(windows::core::Error::from_thread());
    }
    // SAFETY: the view is mapped, and lives as long as the heap.
    let heap =
        unsafe { larp_vk::Heap::from_host(device.par_made(5), at.cast(), info.RegionSize as u64) }
            .map_err(failed)?;
    Ok(Heap(Arc::new((heap, Some(Box::new(view))))))
}

/// `CreatePlacedResource`: `desc` at `offset` in `heap`, which it holds.
pub(crate) fn place(heap: &Heap, offset: u64, desc: &ResourceDesc) -> windows::core::Result<Res> {
    let device = heap.vk().device().par_made(3);
    let r =
        larp_vk::Resource::made(device, desc, Place::Placed(heap.vk(), offset)).map_err(failed)?;
    r.keep("heap", Box::new(heap.clone()));
    Ok(r)
}

/// A buffer of `bytes` at `offset` in `heap`, which it holds.
pub(crate) fn placed_buffer(
    heap: &Heap,
    offset: u64,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<Res> {
    place(heap, offset, &ResourceDesc::buffer(bytes, flags.0 as u32))
}

/// `CreateReservedResource`: a buffer of `bytes` whose tiles are mapped later.
pub(crate) fn reserved(
    device: &Arc<larp_vk::Device>,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> windows::core::Result<Res> {
    larp_vk::Resource::made(
        device.par_made(4),
        &ResourceDesc::buffer(bytes, flags.0 as u32),
        Place::Reserved,
    )
    .map_err(failed)
}
