//! Resources and heaps: buffers and textures on `larp-vk`'s memory.
//!
//! Each is a [`larp_vk::Resource`], which the Vulkan device finds by address (a buffer) and
//! moves to its first layout before lists use it (a texture), with what D3D12 says of it.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::Arc;

use crate::com::*;
use crate::device::Device;
use crate::own::*;
use crate::types::*;

/// `ID3D12Heap`.
pub struct Heap {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) desc: D3D12_HEAP_DESC,
    pub vk: Arc<larp_vk::Heap>,
    /// A view of a file mapping the heap was opened from, unmapped when it goes.
    pub(crate) _view: Option<crate::device::MappedView>,
}

impl HasCommon for Heap {
    fn common(&self) -> &Common {
        &self.common
    }
    fn named(&self, name: &str) {
        self.device.vk.set_name(self.vk.raw, name);
    }
}

impl Heap {
    pub(crate) fn new(
        device: &Arc<Device>,
        desc: D3D12_HEAP_DESC,
        vk: Arc<larp_vk::Heap>,
        view: Option<crate::device::MappedView>,
    ) -> Self {
        Self {
            common: Common::default(),
            device: device.clone(),
            desc,
            vk,
            _view: view,
        }
    }
}

impl ID3D12Heap {
    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }

    pub unsafe fn GetDesc(&self) -> D3D12_HEAP_DESC {
        self.0.desc
    }
}

pub use larp_vk::Memory;

/// `ID3D12Resource`: the Vulkan resource ([`larp_vk::Resource`]) and what D3D12 says of it.
pub struct Resource {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) heap_properties: D3D12_HEAP_PROPERTIES,
    pub(crate) heap_flags: D3D12_HEAP_FLAGS,
    pub native: Arc<larp_vk::Resource>,
    /// The heap a placed resource is in, held as long as it.
    pub(crate) _heap: Option<ID3D12Heap>,
}

impl HasCommon for Resource {
    fn common(&self) -> &Common {
        &self.common
    }
    fn named(&self, name: &str) {
        self.native.set_name(name);
    }
}

impl Resource {
    pub fn buffer(&self) -> Option<&larp_vk::Buffer> {
        self.native.buffer()
    }

    pub fn texture(&self) -> Option<&dyn larp_vk::Texture> {
        self.native.texture()
    }

    pub fn image(&self) -> Option<&larp_vk::Image> {
        self.native.image()
    }

    pub(crate) fn desc0(&self) -> D3D12_RESOURCE_DESC {
        let d = &self.native.desc;
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION(d.dimension as i32),
            Alignment: d.alignment,
            Width: d.width,
            Height: d.height,
            DepthOrArraySize: d.depth_or_array_size,
            MipLevels: d.mip_levels,
            Format: DXGI_FORMAT(d.format as i32),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: d.sample_count,
                Quality: d.sample_quality,
            },
            Layout: D3D12_TEXTURE_LAYOUT(d.layout as i32),
            Flags: D3D12_RESOURCE_FLAGS(d.flags as i32),
        }
    }

    /// Mip levels and array layers (1 for a 3D texture), as D3D12 counts subresources.
    pub(crate) fn mips_layers(&self) -> (u32, u32) {
        self.native.desc.mips_layers()
    }
}

impl ID3D12Resource {
    pub unsafe fn GetDesc(&self) -> D3D12_RESOURCE_DESC {
        self.0.desc0()
    }

    pub unsafe fn GetDesc1(&self) -> D3D12_RESOURCE_DESC1 {
        let d = self.0.desc0();
        D3D12_RESOURCE_DESC1 {
            Dimension: d.Dimension,
            Alignment: d.Alignment,
            Width: d.Width,
            Height: d.Height,
            DepthOrArraySize: d.DepthOrArraySize,
            MipLevels: d.MipLevels,
            Format: d.Format,
            SampleDesc: d.SampleDesc,
            Layout: d.Layout,
            Flags: d.Flags,
            ..Default::default()
        }
    }

    pub unsafe fn GetGPUVirtualAddress(&self) -> u64 {
        self.0.native.address
    }

    pub unsafe fn Map(
        &self,
        _subresource: u32,
        _read: Option<*const D3D12_RANGE>,
        data: Option<*mut *mut c_void>,
    ) -> Result<()> {
        let Some(b) = self.0.buffer() else {
            return Err(invalid("Map of a texture"));
        };
        // SAFETY: the buffer's mapping, the caller's to use as D3D12 has it.
        let Some(bytes) = (unsafe { b.mapped() }) else {
            return Err(invalid("Map of a buffer the processor cannot reach"));
        };
        if let Some(out) = data {
            // SAFETY: the caller's place.
            unsafe { *out = bytes.as_mut_ptr().cast() };
        }
        Ok(())
    }

    pub unsafe fn Unmap(&self, _subresource: u32, _written: Option<*const D3D12_RANGE>) {}

    pub unsafe fn GetHeapProperties(
        &self,
        properties: Option<*mut D3D12_HEAP_PROPERTIES>,
        flags: Option<*mut D3D12_HEAP_FLAGS>,
    ) -> Result<()> {
        // SAFETY: the caller's places.
        unsafe {
            if let Some(p) = properties {
                *p = self.0.heap_properties;
            }
            if let Some(f) = flags {
                *f = self.0.heap_flags;
            }
        }
        Ok(())
    }

    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }

    /// The Vulkan buffer, where this is a buffer.
    pub fn vk_buffer(&self) -> Option<&larp_vk::Buffer> {
        self.0.buffer()
    }

    /// The Vulkan image, where this is a texture.
    pub fn vk_texture(&self) -> Option<&dyn larp_vk::Texture> {
        self.0.texture()
    }

    /// The Vulkan resource.
    pub fn native(&self) -> &Arc<larp_vk::Resource> {
        &self.0.native
    }

    /// The Vulkan views kept for this resource's views (tests).
    #[doc(hidden)]
    pub fn views_kept(&self) -> usize {
        self.0.native.views_kept()
    }
}

/// Where a resource's memory comes from.
pub(crate) enum Place<'a> {
    Committed(&'a D3D12_HEAP_PROPERTIES, D3D12_HEAP_FLAGS),
    Placed(&'a ID3D12Heap, u64),
    Reserved,
    /// In the device's pooled heaps; with leave to make a heap for it; what was done is put in
    /// the cell.
    Pooled(bool, &'a std::cell::Cell<Option<larp_vk::Placement>>),
}

/// D3D12's heap type (and a custom heap's page property) as `larp-vk`'s.
pub(crate) fn heap_kind(p: &D3D12_HEAP_PROPERTIES) -> larp_vk::HeapKind {
    use larp_vk::HeapKind as K;
    match p.Type {
        D3D12_HEAP_TYPE_UPLOAD => K::Upload,
        D3D12_HEAP_TYPE_READBACK => K::Readback,
        D3D12_HEAP_TYPE_GPU_UPLOAD => K::CardUpload,
        D3D12_HEAP_TYPE_CUSTOM => match p.CPUPageProperty {
            D3D12_CPU_PAGE_PROPERTY_WRITE_BACK => K::Readback,
            D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE
                if p.MemoryPoolPreference == D3D12_MEMORY_POOL_L1 =>
            {
                K::CardUpload
            }
            D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE => K::Upload,
            _ => K::Default,
        },
        _ => K::Default,
    }
}

/// The heap properties D3D12 reports for a heap of `kind`.
pub(crate) fn heap_properties(kind: larp_vk::HeapKind) -> D3D12_HEAP_PROPERTIES {
    use larp_vk::HeapKind as K;
    D3D12_HEAP_PROPERTIES {
        Type: match kind {
            K::Default => D3D12_HEAP_TYPE_DEFAULT,
            K::Upload => D3D12_HEAP_TYPE_UPLOAD,
            K::Readback => D3D12_HEAP_TYPE_READBACK,
            K::CardUpload => D3D12_HEAP_TYPE_GPU_UPLOAD,
        },
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    }
}

/// A description as `larp-vk`'s.
pub(crate) fn vk_desc(d: &D3D12_RESOURCE_DESC1) -> larp_vk::ResourceDesc {
    larp_vk::ResourceDesc {
        dimension: d.Dimension.0 as u32,
        alignment: d.Alignment,
        width: d.Width,
        height: d.Height,
        depth_or_array_size: d.DepthOrArraySize,
        mip_levels: d.MipLevels,
        format: d.Format.0 as u32,
        sample_count: d.SampleDesc.Count,
        sample_quality: d.SampleDesc.Quality,
        layout: d.Layout.0 as u32,
        flags: d.Flags.0 as u32,
    }
}

/// A committed resource of the device's default heap made elsewhere (a swap chain's buffer).
pub(crate) fn wrap(device: &Arc<Device>, native: Arc<larp_vk::Resource>) -> Arc<Resource> {
    Arc::new(Resource {
        common: Common::default(),
        device: device.clone(),
        heap_properties: heap_properties(larp_vk::HeapKind::Default),
        heap_flags: D3D12_HEAP_FLAG_NONE,
        native,
        _heap: None,
    })
}

/// A resource of `desc` made at `place`.
pub(crate) fn make(
    device: &Arc<Device>,
    desc: &D3D12_RESOURCE_DESC1,
    place: Place<'_>,
) -> Result<Arc<Resource>> {
    device.alive()?;
    let (heap, heap_properties, heap_flags) = match &place {
        Place::Committed(p, f) => (None, **p, *f),
        Place::Placed(h, _) => (Some((*h).clone()), h.0.desc.Properties, h.0.desc.Flags),
        Place::Reserved | Place::Pooled(..) => (
            None,
            heap_properties(larp_vk::HeapKind::Default),
            D3D12_HEAP_FLAG_NONE,
        ),
    };
    let d = vk_desc(desc);
    let place = match place {
        Place::Committed(p, _) => larp_vk::Place::Committed(heap_kind(p)),
        Place::Placed(h, offset) => larp_vk::Place::Placed(&h.0.vk, offset),
        Place::Reserved => larp_vk::Place::Reserved,
        Place::Pooled(grow, done) => larp_vk::Place::Pooled(device.textures(), grow, done),
    };
    Ok(Arc::new(Resource {
        common: Common::default(),
        device: device.clone(),
        heap_properties,
        heap_flags,
        native: larp_vk::Resource::made(&device.vk, &d, place).map_err(vk)?,
        _heap: heap,
    }))
}
