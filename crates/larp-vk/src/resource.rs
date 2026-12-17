//! Resources: a buffer or a texture on the device's memory, as the layer holds them.
//!
//! A buffer's GPU address is its device address. The device keeps every buffer of a
//! [`Resource`] by its address range, so that what is named by address (root views, vertex,
//! index and indirect buffers, ray tracing's inputs) finds its buffer ([`Device::buffer_at`]).
//! A texture made as a resource is in no layout yet: it is moved to `GENERAL` before the first
//! lists that may use it run ([`Device::take_new_textures`]).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use ash::vk;

use crate::{
    Buffer, Device, Error, Heap, HeapKind, Image, ImageDesc, Level, PlacedImage, Placement, Result,
    Structure, Texture, TextureHeaps,
};

/// `D3D12_RESOURCE_DIMENSION_BUFFER`, `_TEXTURE1D`, `_TEXTURE2D`, `_TEXTURE3D`.
pub(crate) const DIMENSION_BUFFER: u32 = 1;
pub(crate) const DIMENSION_1D: u32 = 2;
pub(crate) const DIMENSION_2D: u32 = 3;
pub(crate) const DIMENSION_3D: u32 = 4;
/// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`, `_ALLOW_DEPTH_STENCIL`,
/// `_ALLOW_UNORDERED_ACCESS`, `_DENY_SHADER_RESOURCE`.
pub(crate) const ALLOW_RENDER_TARGET: u32 = 1;
pub(crate) const ALLOW_DEPTH_STENCIL: u32 = 2;
pub(crate) const ALLOW_UNORDERED_ACCESS: u32 = 4;
pub(crate) const DENY_SHADER_RESOURCE: u32 = 8;

/// What D3D12 says of a resource: `D3D12_RESOURCE_DESC`, field for field and laid out as it
/// (callers read it as theirs), kept with the Vulkan memory it was made as.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    /// A DXGI format.
    pub format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub layout: u32,
    pub flags: u32,
}

impl ResourceDesc {
    /// A buffer of `width` bytes.
    pub fn buffer(width: u64, flags: u32) -> Self {
        Self {
            dimension: DIMENSION_BUFFER,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_count: 1,
            layout: 1, // ROW_MAJOR
            flags,
            ..Self::default()
        }
    }

    /// Mip levels and array layers (1 for a 3D texture), as D3D12 counts subresources.
    pub fn mips_layers(&self) -> (u32, u32) {
        let mips = u32::from(self.mip_levels).max(1);
        let layers = match self.dimension {
            DIMENSION_3D => 1,
            _ => u32::from(self.depth_or_array_size).max(1),
        };
        (mips, layers)
    }

    /// The bytes and alignment it takes in a heap, as D3D12 reports them; `None` for a
    /// description that makes no texture.
    pub fn allocation(&self, device: &Device) -> Option<(u64, u64)> {
        if self.dimension == DIMENSION_BUFFER {
            return Some((self.width.next_multiple_of(65536), 65536));
        }
        let (bytes, align) = Image::allocation(device, &self.image(device).ok()?);
        let align = if self.alignment == 4096 && align <= 4096 && bytes <= 65536 {
            4096
        } else {
            align.max(65536)
        };
        Some((bytes.next_multiple_of(align), align))
    }

    /// A texture's description as Vulkan's.
    pub fn image(&self, device: &Device) -> Result<ImageDesc> {
        let bad = |what: String| Err(Error::Other(what));
        let dim = match self.dimension {
            DIMENSION_1D => vk::ImageType::TYPE_1D,
            DIMENSION_2D => vk::ImageType::TYPE_2D,
            DIMENSION_3D => vk::ImageType::TYPE_3D,
            d => return bad(format!("a texture of dimension {d}")),
        };
        let depth_stencil = self.flags & ALLOW_DEPTH_STENCIL != 0;
        let format = if depth_stencil {
            crate::format::depth(device, self.format)
        } else {
            crate::format::resource(self.format)
        };
        let Some(format) = format else {
            return bad(format!("a texture of DXGI format {}", self.format));
        };
        let samples = match self.sample_count {
            0 | 1 => vk::SampleCountFlags::TYPE_1,
            2 => vk::SampleCountFlags::TYPE_2,
            4 => vk::SampleCountFlags::TYPE_4,
            8 => vk::SampleCountFlags::TYPE_8,
            16 => vk::SampleCountFlags::TYPE_16,
            n => return bad(format!("{n} samples")),
        };
        let mips = match self.mip_levels {
            // every level down to 1x1
            0 => {
                let deep = match dim {
                    vk::ImageType::TYPE_3D => u64::from(self.depth_or_array_size),
                    _ => 1,
                };
                64 - self
                    .width
                    .max(u64::from(self.height))
                    .max(deep)
                    .leading_zeros()
            }
            n => u32::from(n),
        };
        Ok(ImageDesc {
            dim,
            format,
            width: self.width as u32,
            height: self.height.max(1),
            depth_or_layers: u32::from(self.depth_or_array_size).max(1),
            mips,
            samples,
            render_target: self.flags & ALLOW_RENDER_TARGET != 0,
            depth_stencil,
            unordered_access: self.flags & ALLOW_UNORDERED_ACCESS != 0,
            shader_resource: self.flags & DENY_SHADER_RESOURCE == 0,
        })
    }
}

/// What a resource's maker keeps with it ([`Resource::keep`]).
pub type Keepsake = Box<dyn Send + Sync>;

/// Where a resource's memory comes from.
pub enum Place<'a> {
    /// Memory of its own, of a heap of this kind.
    Committed(HeapKind),
    /// At an offset in a heap.
    Placed(&'a Arc<Heap>, u64),
    /// Tiles mapped later (buffers only: `crate::sparse`).
    Reserved,
    /// In pooled heaps (textures only), with leave to make a heap for it; how it was placed
    /// is put in the cell.
    Pooled(
        &'a TextureHeaps,
        bool,
        &'a std::cell::Cell<Option<Placement>>,
    ),
}

/// What a resource is on Vulkan.
pub enum Memory {
    Buffer(Buffer),
    Image(Image),
    /// A texture in a piece of the device's pooled heaps, given back when it goes
    /// ([`crate::TextureHeaps`]).
    Pooled(PlacedImage),
}

/// A buffer or a texture, kept by the device's address map (a buffer) or its new textures (a
/// texture) for as long as it lives.
pub struct Resource {
    pub memory: Memory,
    /// What D3D12 says of it.
    pub desc: ResourceDesc,
    /// A buffer's address (0 for a texture).
    pub address: u64,
    /// Its key among the device's addresses.
    serial: u64,
    pub(crate) device: Arc<Device>,
    /// The ray-tracing structures made in a buffer, by offset and level (top).
    structures: Mutex<HashMap<(u64, bool), Arc<Structure>>>,
    /// The Vulkan views made of it, by description ([`crate::slot`]).
    pub(crate) views: Mutex<HashMap<crate::slot::ViewKey, crate::Kept>>,
    /// The buffer views `views` may hold before those no slot holds are retired.
    pub(crate) retire_at: AtomicUsize,
    /// What its maker keeps with it by key, dropped when it goes ([`Resource::keep`]).
    keepsakes: Mutex<Vec<(&'static str, Keepsake)>>,
}

impl Resource {
    /// `memory` as a resource of `device`: a buffer joins the device's address map, a texture
    /// its new textures.
    /// A resource of `desc` made at `place`. A buffer's alignment is 64 KiB at least, a
    /// texture's 64 KiB unless given, and a texture of 0 mips has its full chain.
    pub fn made(device: &Arc<Device>, desc: &ResourceDesc, place: Place<'_>) -> Result<Arc<Self>> {
        let mut desc = *desc;
        let memory = if desc.dimension == DIMENSION_BUFFER {
            let size = desc.width.max(1);
            desc.alignment = desc.alignment.max(65536);
            Memory::Buffer(match place {
                Place::Committed(kind) => Buffer::committed(device, kind, size),
                Place::Placed(h, offset) => Buffer::placed(h, offset, size),
                Place::Reserved => Buffer::reserved(device, size),
                Place::Pooled(..) => {
                    return Err(Error::Other("a pooled buffer (pools hold textures)".into()));
                }
            }?)
        } else {
            let image = desc.image(device)?;
            desc.mip_levels = image.mips as u16;
            if desc.alignment == 0 {
                desc.alignment = 65536;
            }
            match place {
                Place::Committed(_) => Memory::Image(Image::committed(device, image)?),
                Place::Placed(h, offset) => Memory::Image(Image::placed(h, offset, image)?),
                Place::Pooled(heaps, grow, done) => {
                    let (p, how) = heaps.texture(image, grow)?;
                    done.set(Some(how));
                    Memory::Pooled(p)
                }
                Place::Reserved => {
                    return Err(Error::Other(
                        "reserved textures are not made (only reserved buffers)".into(),
                    ));
                }
            }
        };
        Ok(Self::new(device, memory, desc))
    }

    /// Keeps `thing` under `key` until the resource goes (D3D12's private data): an account
    /// of its memory, the piece of a heap it lies in, a note said when it goes. What was kept
    /// under `key` before goes now.
    pub fn keep(&self, key: &'static str, thing: Keepsake) {
        let mut kept = self.keepsakes.lock().unwrap_or_else(|e| e.into_inner());
        let old = match kept.iter_mut().find(|(k, _)| *k == key) {
            Some((_, t)) => Some(std::mem::replace(t, thing)),
            None => {
                kept.push((key, thing));
                None
            }
        };
        drop(kept);
        drop(old);
    }

    /// The bytes and alignment it takes in a heap, as D3D12 reports them.
    pub fn allocation(&self) -> (u64, u64) {
        self.desc.allocation(&self.device).unwrap_or_default()
    }

    /// The kind of heap its memory is in.
    pub fn kind(&self) -> HeapKind {
        match &self.memory {
            Memory::Buffer(b) => b.heap.as_ref().map_or(HeapKind::Default, |h| h.kind),
            _ => HeapKind::Default,
        }
    }

    pub fn new(device: &Arc<Device>, memory: Memory, desc: ResourceDesc) -> Arc<Self> {
        let address = match &memory {
            Memory::Buffer(b) => b.address,
            _ => 0,
        };
        let resource = Arc::new(Self {
            memory,
            desc,
            address,
            serial: device.resources.serial(),
            device: device.clone(),
            structures: Mutex::default(),
            views: Mutex::default(),
            retire_at: AtomicUsize::new(0),
            keepsakes: Mutex::default(),
        });
        if address != 0 {
            device.resources.insert(&resource);
        }
        if resource.texture().is_some() {
            device.resources.add_new(&resource);
        }
        resource
    }

    pub fn buffer(&self) -> Option<&Buffer> {
        match &self.memory {
            Memory::Buffer(b) => Some(b),
            _ => None,
        }
    }

    pub fn image(&self) -> Option<&Image> {
        match &self.memory {
            Memory::Buffer(_) => None,
            Memory::Image(i) => Some(i),
            Memory::Pooled(p) => Some(&p.image),
        }
    }

    pub fn texture(&self) -> Option<&dyn Texture> {
        self.image().map(|i| i as &dyn Texture)
    }

    /// The ray-tracing structure of `level` at `offset` of this buffer, made once.
    pub fn structure(&self, offset: u64, level: Level) -> Result<Arc<Structure>> {
        let key = (offset, matches!(level, Level::Top));
        let mut made = self.structures.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = made.get(&key) {
            return Ok(s.clone());
        }
        let buffer = self.buffer().ok_or_else(|| {
            crate::Error::Other("a ray-tracing structure in a texture".to_owned())
        })?;
        let size = buffer.size.saturating_sub(offset);
        let s = Arc::new(Structure::new(buffer, offset, size, level)?);
        made.insert(key, s.clone());
        Ok(s)
    }

    /// The ray-tracing structure made at `offset` of this buffer, of either level.
    pub fn existing_structure(&self, offset: u64) -> Option<Arc<Structure>> {
        let made = self.structures.lock().unwrap_or_else(|e| e.into_inner());
        [true, false]
            .iter()
            .find_map(|&top| made.get(&(offset, top)).cloned())
    }

    /// Names it for debuggers.
    pub fn set_name(&self, name: &str) {
        match &self.memory {
            Memory::Buffer(b) => self.device.set_name(b.raw, name),
            Memory::Image(i) => self.device.set_name(i.raw, name),
            Memory::Pooled(p) => self.device.set_name(p.image.raw, name),
        }
    }
}

impl Drop for Resource {
    fn drop(&mut self) {
        if self.address != 0 {
            let bytes = self.buffer().map_or(0, |b| b.size);
            self.device
                .resources
                .remove(self.address, self.serial, bytes);
        }
    }
}

/// A device's resources: its buffers by address range, and the textures and card heaps made
/// since lists last ran.
#[derive(Default)]
pub(crate) struct Registry {
    map: RwLock<Ranges>,
    serial: AtomicU64,
    new_textures: Mutex<Vec<Weak<Resource>>>,
    /// Card heaps whose memory the lanes' next init batch zeroes ([`Device::take_new_heaps`]).
    new_heaps: Mutex<Vec<Weak<Heap>>>,
    /// Buffer views retired, to be destroyed once what was sent has run.
    pub(crate) unheld: Mutex<Vec<Arc<crate::BufferView>>>,
}

/// Buffers by size class (class `c`: at most `2^c` bytes), each by (address, serial): the end
/// of the range and the resource. A buffer holding an address starts at most its class's
/// bound below it, and in that window lie only a few buffers of the class (each more than
/// half the bound, unless aliased), so a lookup asks each class in use for a short range: not
/// every buffer below the address within the largest buffer's size, as one map would.
struct Ranges {
    by: [BTreeMap<(u64, u64), (u64, Weak<Resource>)>; 64],
    /// The classes with buffers.
    used: u64,
}

impl Default for Ranges {
    fn default() -> Self {
        Self {
            by: std::array::from_fn(|_| BTreeMap::new()),
            used: 0,
        }
    }
}

fn class(bytes: u64) -> usize {
    if bytes <= 1 {
        0
    } else {
        (64 - (bytes - 1).leading_zeros() as usize).min(63)
    }
}

impl Registry {
    fn serial(&self) -> u64 {
        self.serial.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn insert(&self, resource: &Arc<Resource>) {
        let bytes = resource.buffer().map_or(0, |b| b.size);
        let c = class(bytes);
        let mut m = self.map.write().unwrap_or_else(|e| e.into_inner());
        m.by[c].insert(
            (resource.address, resource.serial),
            (resource.address + bytes, Arc::downgrade(resource)),
        );
        m.used |= 1 << c;
    }

    fn remove(&self, address: u64, serial: u64, bytes: u64) {
        let c = class(bytes);
        let mut m = self.map.write().unwrap_or_else(|e| e.into_inner());
        m.by[c].remove(&(address, serial));
        if m.by[c].is_empty() {
            m.used &= !(1 << c);
        }
    }

    fn add_new(&self, r: &Arc<Resource>) {
        self.new_textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::downgrade(r));
    }

    pub(crate) fn add_new_heap(&self, h: &Arc<Heap>) {
        let mut heaps = self.new_heaps.lock().unwrap_or_else(|e| e.into_inner());
        // (heaps gone before any lane took them let go of, on a device whose lists are
        // submitted without lanes)
        if heaps.len() >= 64 && heaps.len().is_power_of_two() {
            heaps.retain(|w| w.strong_count() > 0);
        }
        heaps.push(Arc::downgrade(h));
    }
}

impl Device {
    /// The buffer resource that holds `address`, and the address's offset in it: the latest
    /// made of those that do (aliases in one heap may share addresses).
    pub fn buffer_at(&self, address: u64) -> Option<(Arc<Resource>, u64)> {
        let m = self.resources.map.read().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<(u64, &Weak<Resource>, u64)> = None;
        let mut used = m.used;
        while used != 0 {
            let c = used.trailing_zeros() as usize;
            used &= used - 1;
            let bound = if c >= 63 { u64::MAX } else { 1u64 << c };
            let lowest = address.saturating_sub(bound);
            for (&(start, serial), (end, weak)) in
                m.by[c].range((lowest, 0)..=(address, u64::MAX)).rev()
            {
                if address < *end && best.is_none_or(|(s, _, _)| serial > s) {
                    best = Some((serial, weak, start));
                }
            }
        }
        let (_, weak, start) = best?;
        Some((weak.upgrade()?, address - start))
    }

    /// Whether textures were made since [`Device::take_new_textures`] last ran.
    pub fn has_new_textures(&self) -> bool {
        !self
            .resources
            .new_textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// The textures made since the last call that are still alive: to be moved to `GENERAL`
    /// before lists that may use them run.
    pub fn take_new_textures(&self) -> Vec<Arc<Resource>> {
        let taken = std::mem::take(
            &mut *self
                .resources
                .new_textures
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        taken.iter().filter_map(Weak::upgrade).collect()
    }

    /// Whether card heaps were made since [`Device::take_new_heaps`] last ran.
    pub(crate) fn has_new_heaps(&self) -> bool {
        !self
            .resources
            .new_heaps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// The card heaps made since the last call that are still alive: their memory to be zeroed
    /// before lists that may use them run ([`crate::memory::zero_heaps`]).
    pub(crate) fn take_new_heaps(&self) -> Vec<Arc<Heap>> {
        let taken = std::mem::take(
            &mut *self
                .resources
                .new_heaps
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        taken.iter().filter_map(Weak::upgrade).collect()
    }
}
