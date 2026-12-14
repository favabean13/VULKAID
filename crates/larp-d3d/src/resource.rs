//! Resources and heaps: buffers and textures on `larp-vk`'s memory.
//!
//! Each is a [`larp_vk::Resource`], which the Vulkan device finds by address (a buffer) and
//! moves to its first layout before lists use it (a texture), with what D3D12 says of it.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use larp_vk::vk;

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
    pub(crate) desc: D3D12_RESOURCE_DESC1,
    pub(crate) heap_properties: D3D12_HEAP_PROPERTIES,
    pub(crate) heap_flags: D3D12_HEAP_FLAGS,
    pub native: Arc<larp_vk::Resource>,
    /// The heap a placed resource is in, held as long as it.
    pub(crate) _heap: Option<ID3D12Heap>,
    /// The Vulkan views made of it, by description (`crate::descriptor`).
    pub(crate) views: Mutex<HashMap<crate::descriptor::ViewKey, crate::descriptor::Kept>>,
    /// The buffer views `views` may hold before those no slot holds are retired
    /// (`crate::descriptor`).
    pub(crate) retire_at: std::sync::atomic::AtomicUsize,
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
        let d = &self.desc;
        D3D12_RESOURCE_DESC {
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
        }
    }

    /// Mip levels and array layers (1 for a 3D texture), as D3D12 counts subresources.
    pub(crate) fn mips_layers(&self) -> (u32, u32) {
        let mips = u32::from(self.desc.MipLevels).max(1);
        let layers = if self.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(self.desc.DepthOrArraySize).max(1)
        };
        (mips, layers)
    }
}

impl ID3D12Resource {
    pub unsafe fn GetDesc(&self) -> D3D12_RESOURCE_DESC {
        self.0.desc0()
    }

    pub unsafe fn GetDesc1(&self) -> D3D12_RESOURCE_DESC1 {
        self.0.desc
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
        self.0.views.lock().unwrap_or_else(|e| e.into_inner()).len()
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

/// A texture's description as `larp-vk`'s.
pub(crate) fn image_desc(
    device: &larp_vk::Device,
    d: &D3D12_RESOURCE_DESC1,
) -> Result<larp_vk::ImageDesc> {
    let dim = match d.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => vk::ImageType::TYPE_1D,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => vk::ImageType::TYPE_2D,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => vk::ImageType::TYPE_3D,
        _ => return Err(invalid(format!("a texture of dimension {}", d.Dimension.0))),
    };
    let flags = d.Flags;
    let depth_stencil = flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let dxgi = d.Format.0 as u32;
    let format = if depth_stencil {
        larp_vk::format::depth(device, dxgi)
    } else {
        larp_vk::format::resource(dxgi)
    }
    .ok_or_else(|| invalid(format!("a texture of DXGI format {dxgi}")))?;
    let samples = match d.SampleDesc.Count {
        0 | 1 => vk::SampleCountFlags::TYPE_1,
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        n => return Err(invalid(format!("{n} samples"))),
    };
    let mips = if d.MipLevels == 0 {
        // every level down to 1x1
        let largest = d
            .Width
            .max(u64::from(d.Height))
            .max(if dim == vk::ImageType::TYPE_3D {
                u64::from(d.DepthOrArraySize)
            } else {
                1
            });
        64 - largest.leading_zeros()
    } else {
        u32::from(d.MipLevels)
    };
    Ok(larp_vk::ImageDesc {
        dim,
        format,
        width: d.Width as u32,
        height: d.Height.max(1),
        depth_or_layers: u32::from(d.DepthOrArraySize).max(1),
        mips,
        samples,
        render_target: flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
        depth_stencil,
        unordered_access: flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        shader_resource: !flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE),
    })
}

/// A resource of `desc` made at `place`.
pub(crate) fn make(
    device: &Arc<Device>,
    desc: &D3D12_RESOURCE_DESC1,
    place: Place<'_>,
) -> Result<Arc<Resource>> {
    device.alive()?;
    let vkd = &device.vk;
    let mut desc = *desc;
    let (heap, heap_properties, heap_flags) = match &place {
        Place::Committed(p, f) => (None, **p, *f),
        Place::Placed(h, _) => (Some((*h).clone()), h.0.desc.Properties, h.0.desc.Flags),
        Place::Reserved | Place::Pooled(..) => (
            None,
            heap_properties(larp_vk::HeapKind::Default),
            D3D12_HEAP_FLAG_NONE,
        ),
    };
    let memory = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let size = desc.Width.max(1);
        let b = match place {
            Place::Committed(p, _) => larp_vk::Buffer::committed(vkd, heap_kind(p), size),
            Place::Placed(h, offset) => larp_vk::Buffer::placed(&h.0.vk, offset, size),
            Place::Reserved => larp_vk::Buffer::reserved(vkd, size),
            Place::Pooled(..) => return Err(invalid("a pooled buffer (pools hold textures)")),
        }
        .map_err(vk)?;
        desc.Alignment = desc.Alignment.max(65536);
        Memory::Buffer(b)
    } else {
        let image = image_desc(vkd, &desc)?;
        if desc.MipLevels == 0 {
            desc.MipLevels = image.mips as u16;
        }
        let memory = match place {
            Place::Committed(..) => larp_vk::Image::committed(vkd, image).map(Memory::Image),
            Place::Placed(h, offset) => {
                larp_vk::Image::placed(&h.0.vk, offset, image).map(Memory::Image)
            }
            Place::Pooled(grow, done) => device.textures().texture(image, grow).map(|(p, how)| {
                done.set(Some(how));
                Memory::Pooled(p)
            }),
            Place::Reserved => {
                return Err(invalid(
                    "reserved textures are not made (only reserved buffers)",
                ));
            }
        }
        .map_err(vk)?;
        if desc.Alignment == 0 {
            desc.Alignment = 65536;
        }
        memory
    };
    Ok(Arc::new(Resource {
        common: Common::default(),
        device: device.clone(),
        desc,
        heap_properties,
        heap_flags,
        native: larp_vk::Resource::new(vkd, memory),
        _heap: heap,
        views: Mutex::new(HashMap::new()),
        retire_at: std::sync::atomic::AtomicUsize::new(0),
    }))
}
