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

use crate::{Buffer, Device, Image, Level, PlacedImage, Result, Structure, Texture};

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
}

impl Resource {
    /// `memory` as a resource of `device`: a buffer joins the device's address map, a texture
    /// its new textures.
    pub fn new(device: &Arc<Device>, memory: Memory) -> Arc<Self> {
        let address = match &memory {
            Memory::Buffer(b) => b.address,
            _ => 0,
        };
        let resource = Arc::new(Self {
            memory,
            address,
            serial: device.resources.serial(),
            device: device.clone(),
            structures: Mutex::default(),
            views: Mutex::default(),
            retire_at: AtomicUsize::new(0),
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
            self.device.resources.remove(self.address, self.serial);
        }
    }
}

/// A device's resources: its buffers by address range, and the textures made since lists
/// last ran.
#[derive(Default)]
pub(crate) struct Registry {
    /// By (address, serial): the end of the range and the resource; and the largest buffer's
    /// size (how far below an address a buffer holding it may start).
    map: RwLock<(BTreeMap<(u64, u64), (u64, Weak<Resource>)>, u64)>,
    serial: AtomicU64,
    new_textures: Mutex<Vec<Weak<Resource>>>,
    /// Buffer views retired, to be destroyed once what was sent has run.
    pub(crate) unheld: Mutex<Vec<Arc<crate::BufferView>>>,
}

impl Registry {
    fn serial(&self) -> u64 {
        self.serial.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn insert(&self, resource: &Arc<Resource>) {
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

    fn add_new(&self, r: &Arc<Resource>) {
        self.new_textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::downgrade(r));
    }
}

impl Device {
    /// The buffer resource that holds `address`, and the address's offset in it: the latest
    /// made of those that do (aliases in one heap may share addresses).
    pub fn buffer_at(&self, address: u64) -> Option<(Arc<Resource>, u64)> {
        let m = self.resources.map.read().unwrap_or_else(|e| e.into_inner());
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
}
