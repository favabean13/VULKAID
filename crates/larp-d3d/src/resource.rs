//! Resources and heaps: buffers and textures on `larp-vk`'s memory.
//!
//! A buffer's GPU virtual address is its Vulkan device address; the device keeps every buffer
//! by its address range ([`Addresses`]) so that what D3D12 binds by address (root views,
//! vertex, index and indirect buffers, ray tracing's inputs) finds its buffer. A texture made
//! here is in no layout yet: it is moved to `GENERAL` before the first lists that may use it
//! run ([`Inits`]).

#![allow(non_snake_case)]

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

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

/// What a resource is on Vulkan.
pub enum Memory {
    Buffer(larp_vk::Buffer),
    Image(larp_vk::Image),
    /// A texture in a piece of the device's pooled heaps, given back when it goes
    /// ([`ID3D12Device::CreatePooledTexture`]).
    Pooled(larp_vk::PlacedImage),
}

/// `ID3D12Resource`.
pub struct Resource {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) desc: D3D12_RESOURCE_DESC1,
    pub(crate) heap_properties: D3D12_HEAP_PROPERTIES,
    pub(crate) heap_flags: D3D12_HEAP_FLAGS,
    pub memory: Memory,
    /// The heap a placed resource is in, held as long as it.
    pub(crate) _heap: Option<ID3D12Heap>,
    /// A buffer's address and its key among the device's addresses.
    pub(crate) address: u64,
    pub(crate) serial: u64,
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
        match &self.memory {
            Memory::Buffer(b) => self.device.vk.set_name(b.raw, name),
            Memory::Image(i) => self.device.vk.set_name(i.raw, name),
            Memory::Pooled(p) => self.device.vk.set_name(p.image.raw, name),
        }
    }
}

impl Drop for Resource {
    fn drop(&mut self) {
        if self.address != 0 {
            self.device.addresses.remove(self.address, self.serial);
        }
    }
}

impl Resource {
    pub fn buffer(&self) -> Option<&larp_vk::Buffer> {
        match &self.memory {
            Memory::Buffer(b) => Some(b),
            _ => None,
        }
    }

    pub fn texture(&self) -> Option<&dyn larp_vk::Texture> {
        self.image().map(|i| i as &dyn larp_vk::Texture)
    }

    pub fn image(&self) -> Option<&larp_vk::Image> {
        match &self.memory {
            Memory::Buffer(_) => None,
            Memory::Image(i) => Some(i),
            Memory::Pooled(p) => Some(&p.image),
        }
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
        self.0.address
    }

    pub unsafe fn Map(
        &self,
        _subresource: u32,
        _read: Option<*const D3D12_RANGE>,
        data: Option<*mut *mut c_void>,
    ) -> Result<()> {
        let Memory::Buffer(b) = &self.0.memory else {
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

    /// The Vulkan views kept for this resource's views (tests).
    #[doc(hidden)]
    pub fn views_kept(&self) -> usize {
        self.0.views.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Every buffer of a device by its address range, for what D3D12 names by address.
#[derive(Default)]
pub(crate) struct Addresses {
    map: RwLock<(BTreeMap<(u64, u64), (u64, Weak<Resource>)>, u64)>,
    serial: AtomicU64,
}

impl Addresses {
    /// A key for a buffer at `address` of `bytes` (inserted with [`Addresses::insert`]).
    pub(crate) fn serial(&self) -> u64 {
        self.serial.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(crate) fn insert(&self, resource: &Arc<Resource>) {
        let bytes = resource.buffer().map_or(0, |b| b.size);
        let mut m = self.map.write().unwrap_or_else(|e| e.into_inner());
        m.0.insert(
            (resource.address, resource.serial),
            (resource.address + bytes, Arc::downgrade(resource)),
        );
        m.1 = m.1.max(bytes);
    }

    fn remove(&self, address: u64, serial: u64) {
        let mut m = self.map.write().unwrap_or_else(|e| e.into_inner());
        m.0.remove(&(address, serial));
    }

    /// The buffer that holds `address`, and the address's offset in it: the latest made of
    /// those that do (aliases in one heap may share addresses).
    pub(crate) fn find(&self, address: u64) -> Option<(Arc<Resource>, u64)> {
        let m = self.map.read().unwrap_or_else(|e| e.into_inner());
        let lowest = address.saturating_sub(m.1);
        let mut best: Option<(u64, &Weak<Resource>, u64)> = None;
        for (&(start, serial), (end, weak)) in m.0.range((lowest, 0)..=(address, u64::MAX)).rev() {
            if address < *end && best.is_none_or(|(s, _, _)| serial > s) {
                best = Some((serial, weak, start));
            }
        }
        let (_, weak, start) = best?;
        Some((weak.upgrade()?, address - start))
    }
}

/// Textures made since lists last ran: moved from `UNDEFINED` to `GENERAL` before the next
/// lists run on any queue, and every later submission waits for that.
#[derive(Default)]
pub(crate) struct Inits {
    pub(crate) pending: Mutex<Vec<Weak<Resource>>>,
}

impl Inits {
    pub(crate) fn add(&self, r: &Arc<Resource>) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::downgrade(r));
    }

    pub(crate) fn any(&self) -> bool {
        !self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    pub(crate) fn take(&self) -> Vec<Arc<Resource>> {
        let taken = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()));
        taken.iter().filter_map(Weak::upgrade).collect()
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
    let address = match &memory {
        Memory::Buffer(b) => b.address,
        _ => 0,
    };
    let resource = Arc::new(Resource {
        common: Common::default(),
        device: device.clone(),
        desc,
        heap_properties,
        heap_flags,
        memory,
        _heap: heap,
        address,
        serial: device.addresses.serial(),
        views: Mutex::new(HashMap::new()),
        retire_at: std::sync::atomic::AtomicUsize::new(0),
    });
    if address != 0 {
        device.addresses.insert(&resource);
    }
    if resource.texture().is_some() {
        device.inits.add(&resource);
    }
    Ok(resource)
}
