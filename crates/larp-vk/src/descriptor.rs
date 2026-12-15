//! D3D12's shader-visible descriptor heaps, indexed directly by the programs (SM 6.6's
//! `ResourceDescriptorHeap` and `SamplerDescriptorHeap`, which the translated programs read as
//! set 2 and set 3, binding 0).
//!
//! Two ways, by what the device has:
//!
//! - **Descriptor heaps** (`VK_EXT_descriptor_heap`, [`crate::Caps::descriptor_heap`]): each heap
//!   is memory the CPU writes and the programs read through, bound by its address
//!   (`vkCmdBindResourceHeapEXT`), as D3D12's are. A slot is [`HeapMode::view_stride`] bytes,
//!   written by the driver's encoding (`vkWriteResourceDescriptorsEXT`) straight into it; copies
//!   are copies of bytes. Its size is the driver's heap limit, not one descriptor set's. The
//!   pipelines map set 2 and 3 onto the heaps ([`crate::root`]).
//! - **Descriptor sets**: the view heap is one array of mutable descriptors
//!   (`VK_EXT_mutable_descriptor_type`): a slot holds whatever kind of view the title made
//!   there, and each program reads the slot as the kind it declares. Writes and copies are
//!   allowed while lists that read the heap are recorded or running (update-after-bind). Updates
//!   take a lock (a set is updated by one thread at a time).
//!
//! Each heap of either kind has a spare slot past the title's: a null view, and a sampler, for
//! descriptors pushed without one ([`DescriptorHeaps::null_slot`]). A sampler heap as large as
//! the device's (D3D12's 2048) has no room for one: its last slot stands in, and every sampler
//! slot holds a default sampler until the title writes it.

use std::sync::{Arc, Mutex};

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};
use crate::heapapi::{self as h, HeapMode};
use crate::structure::Structure;
use crate::view::{BufferView, ImageView, ViewDesc};

/// The kinds of view a view heap slot may hold (and ray-tracing structures, where the device
/// has ray queries).
const VIEW_TYPES: [vk::DescriptorType; 6] = [
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
];

fn view_types(device: &Device) -> &'static [vk::DescriptorType] {
    if device.caps.ray_query {
        &VIEW_TYPES
    } else {
        &VIEW_TYPES[..5]
    }
}

/// What a view heap slot holds: a D3D12 SRV, UAV or a null view. It keeps the Vulkan object
/// it names (the heap path writes from the object's description).
#[derive(Clone, Default)]
pub enum View {
    /// A null view: reads give zeros, writes are dropped (`robustness2`'s null descriptors).
    /// A sampled image's null: for a slot no shader reads as another kind (see [`View::NullOf`]).
    #[default]
    Null,
    /// A null view of a kind, for a slot a shader reads as that kind: with descriptor heaps a
    /// descriptor is read as the shader's kind whatever it was written as, and the driver's
    /// null of one kind is not another's (a storage image written through a sampled image's
    /// null writes wherever its bytes say).
    NullOf(NullKind),
    /// A texture SRV.
    Sampled(Arc<ImageView>),
    /// A texture UAV.
    Storage(Arc<ImageView>),
    /// A typed buffer SRV.
    UniformTexel(Arc<BufferView>),
    /// A typed buffer UAV.
    StorageTexel(Arc<BufferView>),
    /// A raw or structured buffer SRV or UAV (or a CBV): bytes `offset..offset + range` of
    /// `buffer`, whose first byte is at `address`.
    Bytes {
        buffer: vk::Buffer,
        address: u64,
        offset: u64,
        range: u64,
    },
    /// A ray-tracing structure (an SRV of `RAYTRACING_ACCELERATION_STRUCTURE`).
    Structure(Arc<Structure>),
    /// A texture SRV (`storage` false) or UAV by its description, with no Vulkan view: what
    /// descriptor heaps encode ([`DescriptorHeaps::writes_described`]). Made by [`View::image`].
    Image {
        image: vk::Image,
        desc: ViewDesc,
        storage: bool,
    },
    /// A typed buffer SRV or UAV by its description: `range` bytes at card address `address`
    /// as `format`, with no Vulkan view. Descriptor heaps only.
    Texel {
        format: vk::Format,
        address: u64,
        range: u64,
        storage: bool,
    },
}

impl View {
    /// A texture view of `image` as `desc` says, by description ([`View::Image`]); refused if
    /// it does not fit the image's levels and layers, or its view type is not one the image may
    /// be viewed as (no view is made that would have said so).
    pub fn image(
        image: &dyn crate::memory::Texture,
        desc: ViewDesc,
        storage: bool,
    ) -> Result<Self> {
        crate::view::check(image, &desc)?;
        crate::view::check_type(image.desc(), &desc)?;
        Ok(Self::Image {
            image: image.image(),
            desc,
            storage,
        })
    }
}

/// The kind of a null view ([`View::NullOf`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullKind {
    Sampled,
    Storage,
    UniformTexel,
    StorageTexel,
    Bytes,
}

impl NullKind {
    const ALL: [Self; 5] = [
        Self::Sampled,
        Self::Storage,
        Self::UniformTexel,
        Self::StorageTexel,
        Self::Bytes,
    ];

    fn ty(self) -> vk::DescriptorType {
        match self {
            Self::Sampled => vk::DescriptorType::SAMPLED_IMAGE,
            Self::Storage => vk::DescriptorType::STORAGE_IMAGE,
            Self::UniformTexel => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            Self::StorageTexel => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            Self::Bytes => vk::DescriptorType::STORAGE_BUFFER,
        }
    }
}

impl std::fmt::Debug for View {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Null => f.write_str("Null"),
            Self::NullOf(k) => write!(f, "Null({k:?})"),
            Self::Sampled(v) => write!(f, "Sampled({:?})", v.raw),
            Self::Storage(v) => write!(f, "Storage({:?})", v.raw),
            Self::UniformTexel(v) => write!(f, "UniformTexel({:?})", v.raw),
            Self::StorageTexel(v) => write!(f, "StorageTexel({:?})", v.raw),
            Self::Bytes {
                address,
                offset,
                range,
                ..
            } => write!(f, "Bytes({:#x}+{offset}, {range})", address),
            Self::Structure(s) => write!(f, "Structure({:#x})", s.address),
            Self::Image {
                image,
                desc,
                storage,
            } => {
                write!(f, "Image({image:?}, {desc:?}, storage {storage})")
            }
            Self::Texel {
                format,
                address,
                range,
                storage,
            } => write!(
                f,
                "Texel({address:#x}, {range}, {format:?}, storage {storage})"
            ),
        }
    }
}

/// What a list binds for a heap: its descriptor set, or (with descriptor heaps) its memory.
/// Any heap's is bound with any other's ([`crate::List::bind_sets`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeapBind {
    pub(crate) set: vk::DescriptorSet,
    /// The heap's range, and its range reserved for the driver (offset, size).
    pub(crate) address: u64,
    pub(crate) size: u64,
    pub(crate) reserved: (u64, u64),
    /// The spare slot ([`DescriptorHeaps::null_slot`]).
    pub(crate) spare: u32,
    /// The card address of zeroed bytes ([`ZEROS`]) that null buffers pushed by address read.
    pub(crate) zeros: u64,
}

/// Bytes kept zero beside each heap's memory, read by null buffers pushed by address (a
/// pushed address has no null; D3D12's null root views read zeros).
const ZEROS: u64 = 65536;

impl HeapBind {
    pub(crate) fn info(&self) -> h::BindHeapInfo {
        h::BindHeapInfo {
            s_type: h::st::BIND_HEAP_INFO,
            p_next: std::ptr::null(),
            heap_range: h::DeviceAddressRange {
                address: self.address,
                size: self.size,
            },
            reserved_range_offset: self.reserved.0,
            reserved_range_size: self.reserved.1,
        }
    }
}

/// One heap's memory with descriptor heaps: mapped, and bound by its address.
struct Region {
    /// The CPU's address of slot 0.
    at: *mut u8,
    stride: usize,
    bind: HeapBind,
}

/// A buffer of descriptor heap memory holding a view region and a sampler region.
struct HeapMemory {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    views: Region,
    samplers: Region,
    /// A null view's bytes, copied into slots made null: a sampled image's, and each kind's
    /// ([`View::NullOf`], by [`NullKind`]).
    null: Box<[u8]>,
    nulls: [Box<[u8]>; 5],
    /// With breadcrumbs: what each view slot was last written with ([`slots_near`]).
    notes: Option<Arc<Notes>>,
}

/// With breadcrumbs (`crate::addresses::on`): what each slot of a heap's view region was last
/// written with, for a fault report's look at the slots whose bytes name the faulting address
/// ([`slots_near`]).
struct Notes {
    /// The view region's CPU address, its stride and slots.
    at: usize,
    stride: usize,
    slots: u32,
    what: Mutex<Vec<Option<Box<str>>>>,
}

impl Notes {
    fn note(&self, slot: u32, what: impl FnOnce() -> String) {
        if let Some(w) = self
            .what
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(slot as usize)
        {
            *w = Some(what().into_boxed_str());
        }
    }
}

/// Every heap's [`Notes`], while the heap lives.
static NOTES: Mutex<Vec<std::sync::Weak<Notes>>> = Mutex::new(Vec::new());

/// A view as a fault report tells it: its kind and, for an image, what the image is.
fn told(view: &View) -> String {
    match view {
        View::Image { image, .. } => format!(
            "{view:?} of {}",
            crate::addresses::told(vk::Handle::as_raw(*image))
                .unwrap_or_else(|| "an image not described".into())
        ),
        View::Sampled(v) | View::Storage(v) => format!(
            "{view:?} of {}",
            crate::addresses::told(vk::Handle::as_raw(v.image))
                .unwrap_or_else(|| "an image not described".into())
        ),
        _ => format!("{view:?}"),
    }
}

/// With breadcrumbs: the view slots whose bytes, read as an address (whole, or shifted by
/// 8 or 12 bits, in any dword-aligned 8 bytes), come within 16 MiB of `address` or of it
/// without bit 47 (a fault report's address may be sign-extended or tagged), with what each
/// was last written with: a descriptor of another kind read as the shader's, or one that
/// went stale, shows here. Empty when nothing is noted.
pub(crate) fn slots_near(address: u64) -> String {
    const NEAR: u64 = 16 << 20;
    const LOW48: u64 = 0x0000_ffff_ffff_ffff;
    let targets = [address & LOW48, address & LOW48 & !(1 << 47)];
    let heaps: Vec<Arc<Notes>> = NOTES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .collect();
    if heaps.is_empty() {
        return String::new();
    }
    let mut found = Vec::new();
    let mut count = 0u64;
    for (h, notes) in heaps.iter().enumerate() {
        let bytes = notes.slots as usize * notes.stride;
        let mut copy = vec![0u8; bytes];
        // SAFETY: the view region of a live heap's mapping (its notes are alive with it).
        unsafe { std::ptr::copy_nonoverlapping(notes.at as *const u8, copy.as_mut_ptr(), bytes) };
        let what = notes.what.lock().unwrap_or_else(|e| e.into_inner());
        for (slot, d) in copy.chunks_exact(notes.stride).enumerate() {
            let hit = (0..d.len().saturating_sub(7)).step_by(4).any(|k| {
                let v = u64::from_le_bytes(d[k..k + 8].try_into().unwrap_or_default());
                v != 0
                    && [0u32, 8, 12].iter().any(|&s| {
                        let a = (v << s) & LOW48;
                        a >= 1 << 32 && targets.iter().any(|&t| a.abs_diff(t) < NEAR)
                    })
            });
            if !hit {
                continue;
            }
            count += 1;
            if found.len() < 12 {
                let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
                let last = what.get(slot).and_then(|w| w.as_deref()).unwrap_or(
                    "nothing noted (written before the notes, or by a copy of unnoted slots)",
                );
                found.push(format!(
                    "heap {h} slot {slot}: {hex}, last written with {last}"
                ));
            }
        }
    }
    format!(
        " [view slots whose bytes name it: {count}{}{}]",
        if found.is_empty() { "" } else { "; " },
        found.join("; ")
    )
}

// SAFETY: the mapping is plain memory; slots are written as D3D12's are (a slot by one thread).
unsafe impl Send for HeapMemory {}
// SAFETY: as above.
unsafe impl Sync for HeapMemory {}

pub struct DescriptorHeaps {
    device: Arc<Device>,
    /// The sets' layouts (null with descriptor heaps).
    pub view_layout: vk::DescriptorSetLayout,
    pub sampler_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    view_set: vk::DescriptorSet,
    sampler_set: vk::DescriptorSet,
    /// The title's slots (the spare slot is past them).
    pub views: u32,
    pub samplers: u32,
    /// Sampler slots in all: the title's and, with descriptor heaps where there is room, the
    /// spare.
    sampler_slots: u32,
    lock: Mutex<()>,
    memory: Option<HeapMemory>,
}

/// Samplers a pipeline layout keeps beside a sampler heap's for its static ones.
const STATIC_SAMPLERS_ROOM: u32 = 2048;

impl DescriptorHeaps {
    /// The device the heaps are on.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    /// A view heap of `views` slots and a sampler heap of `samplers`. More than the device
    /// allows ([`Self::most_views`], [`Self::most_samplers`]) is refused, as D3D12 refuses a
    /// shader-visible heap past its limit: callers size their heaps by what is made (`larp-gpu`
    /// asks for 2^21 views, then for 1,000,000).
    pub fn new(device: &Arc<Device>, views: u32, samplers: u32) -> Result<Self> {
        let (most_views, most_samplers) = (Self::most_views(device), Self::most_samplers(device));
        if views > most_views || samplers > most_samplers {
            return Err(Error::Other(format!(
                "a descriptor heap of {views} views and {samplers} samplers: the device takes \
                 {most_views} and {most_samplers}"
            )));
        }
        let views = views.max(1);
        let samplers = samplers.max(1);
        if let Some(mode) = &device.heap {
            // (a spare sampler where the device has room: else the last slot is the spare)
            let sampler_slots = samplers + u32::from(samplers < mode.most_samplers());
            let memory = HeapMemory::new(device, mode, views + 1, sampler_slots)?;
            let heaps = Self {
                device: device.clone(),
                view_layout: vk::DescriptorSetLayout::null(),
                sampler_layout: vk::DescriptorSetLayout::null(),
                pool: vk::DescriptorPool::null(),
                view_set: vk::DescriptorSet::null(),
                sampler_set: vk::DescriptorSet::null(),
                views,
                samplers,
                sampler_slots,
                lock: Mutex::new(()),
                memory: Some(memory),
            };
            heaps.null_views(0, views + 1);
            // (Vulkan has no null sampler: the spare and every slot the title has not written
            // yet hold a default one, written once and copied)
            let last = sampler_slots - 1;
            heaps.write_sampler(last, device.sampler(&crate::SamplerDesc::default())?);
            if let Some(m) = &heaps.memory {
                (0..last).for_each(|slot| m.samplers.copy(slot, last, 1));
            }
            return Ok(heaps);
        }
        let lists =
            [vk::MutableDescriptorTypeListEXT::default().descriptor_types(view_types(device))];
        let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING
            | vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT];
        let layout = |ty: vk::DescriptorType,
                      count: u32,
                      mutable: bool|
         -> Result<vk::DescriptorSetLayout> {
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(ty)
                .descriptor_count(count)
                .stage_flags(vk::ShaderStageFlags::ALL)];
            let mut binding_flags =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let mut types = vk::MutableDescriptorTypeCreateInfoEXT::default()
                .mutable_descriptor_type_lists(&lists);
            let mut info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .bindings(&binding)
                .push_next(&mut binding_flags);
            if mutable {
                info = info.push_next(&mut types);
            }
            unsafe { device.raw.create_descriptor_set_layout(&info, None) }
                .map_err(vk_err("vkCreateDescriptorSetLayout"))
        };
        // (every heap's layouts the same, the most the device has, and each set as long as it
        // asks: so that one heap's view set and another's sampler set bind together, as
        // `SetDescriptorHeaps` binds two heaps, and a pipeline made with any heap's layouts binds
        // every heap's sets)
        let view_layout = layout(vk::DescriptorType::MUTABLE_EXT, most_views, true)?;
        let sampler_layout = layout(vk::DescriptorType::SAMPLER, most_samplers, false)?;
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::MUTABLE_EXT,
                descriptor_count: views,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: samplers,
            },
        ];
        // (the pool's mutable sizes name their types as the layout's do: one list per size)
        let pool_lists = [lists[0], vk::MutableDescriptorTypeListEXT::default()];
        let mut types = vk::MutableDescriptorTypeCreateInfoEXT::default()
            .mutable_descriptor_type_lists(&pool_lists);
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(2)
            .pool_sizes(&sizes)
            .push_next(&mut types);
        let pool = unsafe { device.raw.create_descriptor_pool(&info, None) }
            .map_err(vk_err("vkCreateDescriptorPool"))?;
        let layouts = [view_layout, sampler_layout];
        let counts = [views, samplers];
        let mut variable = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
            .descriptor_counts(&counts);
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts)
            .push_next(&mut variable);
        let sets = unsafe { device.raw.allocate_descriptor_sets(&info) }
            .map_err(vk_err("vkAllocateDescriptorSets"))?;
        let heaps = Self {
            device: device.clone(),
            view_layout,
            sampler_layout,
            pool,
            view_set: sets[0],
            sampler_set: sets[1],
            views,
            samplers,
            sampler_slots: samplers,
            lock: Mutex::new(()),
            memory: None,
        };
        // every slot starts null, as a D3D12 heap's reads of unwritten slots are taken to be
        // (the title's are not defined; ours read zeros)
        heaps.null_views(0, views);
        Ok(heaps)
    }

    /// Slots past the title's: with descriptor heaps, one (a null view, a default sampler) that
    /// pushed nulls name, since Vulkan has no null sampler and a pushed index no null.
    fn spare(&self) -> u32 {
        u32::from(self.memory.is_some())
    }

    /// What a list binds for the view heap ([`crate::List::bind_sets`]).
    pub fn view_bind(&self) -> HeapBind {
        match &self.memory {
            Some(m) => m.views.bind,
            None => HeapBind {
                set: self.view_set,
                spare: self.views,
                ..HeapBind::default()
            },
        }
    }

    /// What a list binds for the sampler heap.
    pub fn sampler_bind(&self) -> HeapBind {
        match &self.memory {
            Some(m) => m.samplers.bind,
            None => HeapBind {
                set: self.sampler_set,
                spare: self.samplers,
                ..HeapBind::default()
            },
        }
    }

    /// The most view slots a heap may have on `device`: with descriptor heaps the driver's heap
    /// size; with sets, one set's (a mutable slot counts against the limit of every kind it may
    /// hold). With descriptor heaps one slot is kept spare.
    pub fn most_views(device: &Device) -> u32 {
        if let Some(mode) = &device.heap {
            return mode.most_views().saturating_sub(1);
        }
        let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut accel = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut v12);
        if device.caps.ray_query {
            p2 = p2.push_next(&mut accel);
        }
        unsafe {
            device
                .instance
                .get_physical_device_properties2(device.physical, &mut p2)
        };
        let structures = if device.caps.ray_query {
            accel
                .max_descriptor_set_update_after_bind_acceleration_structures
                .min(accel.max_per_stage_descriptor_update_after_bind_acceleration_structures)
        } else {
            u32::MAX
        };
        [
            v12.max_descriptor_set_update_after_bind_sampled_images,
            v12.max_descriptor_set_update_after_bind_storage_images,
            v12.max_descriptor_set_update_after_bind_storage_buffers,
            v12.max_per_stage_descriptor_update_after_bind_sampled_images,
            v12.max_per_stage_descriptor_update_after_bind_storage_images,
            v12.max_per_stage_descriptor_update_after_bind_storage_buffers,
            v12.max_per_stage_update_after_bind_resources,
            structures,
        ]
        .into_iter()
        .min()
        .unwrap_or(0)
    }

    /// The most samplers a sampler heap may hold: with descriptor heaps the driver's heap size;
    /// with sets, what the device takes in one set updated after binding, less room for a root
    /// signature's static samplers, which a pipeline layout counts with the heap's (D3D12 allows
    /// 2032). With descriptor heaps all of the driver's (a spare slot past them only where
    /// there is room).
    pub fn most_samplers(device: &Device) -> u32 {
        if let Some(mode) = &device.heap {
            return mode.most_samplers();
        }
        let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut v12);
        unsafe {
            device
                .instance
                .get_physical_device_properties2(device.physical, &mut p2)
        };
        let most = v12
            .max_descriptor_set_update_after_bind_samplers
            .min(v12.max_per_stage_descriptor_update_after_bind_samplers);
        most.saturating_sub(STATIC_SAMPLERS_ROOM)
            .max(most.min(2048))
    }

    /// `CreateShaderResourceView` / `CreateUnorderedAccessView` into slot `slot` of the view heap.
    pub fn write_view(&self, slot: u32, view: &View) {
        if let Some(m) = &self.memory {
            if slot <= self.views {
                // (with descriptor heaps, the spare slot past the title's is ours too)
                m.write_view(&self.device, slot, view);
            }
            return;
        }
        let image = |v: vk::ImageView, layout| {
            [vk::DescriptorImageInfo::default()
                .image_view(v)
                .image_layout(layout)]
        };
        let mut images = [vk::DescriptorImageInfo::default()];
        let buffers: [vk::DescriptorBufferInfo; 1];
        let texels: [vk::BufferView; 1];
        let structures: [vk::AccelerationStructureKHR; 1];
        let mut structure = vk::WriteDescriptorSetAccelerationStructureKHR::default();
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.view_set)
            .dst_binding(0)
            .dst_array_element(slot);
        let write = match view {
            // (any kind of the slot's list will do for a null view)
            View::Null => write
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&images),
            &View::NullOf(kind) => match kind {
                NullKind::Sampled | NullKind::Storage => {
                    write.descriptor_type(kind.ty()).image_info(&images)
                }
                NullKind::UniformTexel | NullKind::StorageTexel => {
                    texels = [vk::BufferView::null()];
                    write.descriptor_type(kind.ty()).texel_buffer_view(&texels)
                }
                NullKind::Bytes => {
                    buffers = [vk::DescriptorBufferInfo::default().range(vk::WHOLE_SIZE)];
                    write.descriptor_type(kind.ty()).buffer_info(&buffers)
                }
            },
            View::Sampled(v) => {
                images = image(v.raw, vk::ImageLayout::GENERAL);
                write
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&images)
            }
            View::Storage(v) => {
                images = image(v.raw, vk::ImageLayout::GENERAL);
                write
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&images)
            }
            View::UniformTexel(v) => {
                texels = [v.raw];
                write
                    .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                    .texel_buffer_view(&texels)
            }
            View::StorageTexel(v) => {
                texels = [v.raw];
                write
                    .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                    .texel_buffer_view(&texels)
            }
            View::Bytes {
                buffer,
                offset,
                range,
                ..
            } => {
                buffers = [vk::DescriptorBufferInfo::default()
                    .buffer(*buffer)
                    .offset(*offset)
                    .range(*range)];
                write
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffers)
            }
            View::Image { .. } | View::Texel { .. } => {
                tracing::warn!(
                    slot,
                    ?view,
                    "a view by description in a descriptor set: null"
                );
                write
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&images)
            }
            View::Structure(s) => {
                structures = [s.raw];
                structure = structure.acceleration_structures(&structures);
                let mut write = write
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .push_next(&mut structure);
                write.descriptor_count = 1;
                write
            }
        };
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { self.device.raw.update_descriptor_sets(&[write], &[]) };
    }

    /// Whether views are written from their descriptions (descriptor heaps): [`View::Image`]
    /// and [`View::Texel`] then stand for texture and typed buffer views, with no Vulkan view
    /// made. Without, they are written as null views.
    pub fn writes_described(&self) -> bool {
        self.memory.is_some()
    }

    /// Null views in slots `from..from + n`.
    pub fn null_views(&self, from: u32, n: u32) {
        let n = n.min((self.views + self.spare()).saturating_sub(from));
        if let Some(m) = &self.memory {
            if let Some(notes) = &m.notes {
                for slot in from..from + n {
                    notes.note(slot, || "Null (made null)".into());
                }
            }
            for slot in from..from + n {
                // SAFETY: a slot of the region (`n` is bounded by it), the null's size.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        m.null.as_ptr(),
                        m.views.at.add(slot as usize * m.views.stride),
                        m.null.len(),
                    )
                };
            }
            return;
        }
        const CHUNK: u32 = 4096;
        let nulls = vec![vk::DescriptorImageInfo::default(); n.min(CHUNK) as usize];
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut at = from;
        while at < from + n {
            let k = CHUNK.min(from + n - at);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(self.view_set)
                .dst_binding(0)
                .dst_array_element(at)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&nulls[..k as usize]);
            unsafe { self.device.raw.update_descriptor_sets(&[write], &[]) };
            at += k;
        }
    }

    /// `CreateSampler` into slot `slot` of the sampler heap.
    pub fn write_sampler(&self, slot: u32, sampler: vk::Sampler) {
        if slot >= self.sampler_slots {
            return;
        }
        if let Some(m) = &self.memory {
            let made = self.device.with_sampler_info(sampler, true, |info| {
                let range = h::HostAddressRange {
                    // SAFETY: a slot of the region.
                    address: unsafe { m.samplers.at.add(slot as usize * m.samplers.stride) }.cast(),
                    size: m.samplers.stride,
                };
                // SAFETY: one create info and one range in the heap's mapping.
                unsafe {
                    (self.device.heap_mode().fns.write_samplers)(
                        self.device.raw.handle(),
                        1,
                        info,
                        &range,
                    )
                }
            });
            match made {
                Some(vk::Result::SUCCESS) => {}
                other => tracing::warn!(?other, slot, "a sampler descriptor was not written"),
            }
            return;
        }
        let info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.sampler_set)
            .dst_binding(0)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&info);
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { self.device.raw.update_descriptor_sets(&[write], &[]) };
    }

    /// `CopyDescriptorsSimple` within the view heap: `n` slots from `from` to `to`.
    pub fn copy_views(&self, to: u32, from: u32, n: u32) {
        let end = self.views;
        if to.max(from).saturating_add(n) > end {
            return;
        }
        match &self.memory {
            Some(m) => {
                if let Some(notes) = &m.notes {
                    let mut what = notes.what.lock().unwrap_or_else(|e| e.into_inner());
                    let moved: Vec<Option<Box<str>>> = (from..from + n)
                        .map(|s| what.get(s as usize).cloned().flatten())
                        .collect();
                    for (i, w) in moved.into_iter().enumerate() {
                        if let Some(slot) = what.get_mut(to as usize + i) {
                            *slot = w.map(|w| {
                                format!("a copy of slot {}: {w}", from as usize + i)
                                    .into_boxed_str()
                            });
                        }
                    }
                }
                m.views.copy(to, from, n)
            }
            None => self.copy(self.view_set, to, from, n),
        }
    }

    /// `CopyDescriptorsSimple` within the sampler heap.
    pub fn copy_samplers(&self, to: u32, from: u32, n: u32) {
        let end = self.samplers;
        if to.max(from).saturating_add(n) > end {
            return;
        }
        match &self.memory {
            Some(m) => m.samplers.copy(to, from, n),
            None => self.copy(self.sampler_set, to, from, n),
        }
    }

    fn copy(&self, set: vk::DescriptorSet, to: u32, from: u32, n: u32) {
        if n == 0 || to == from {
            return;
        }
        let one = |to: u32, from: u32, n: u32| {
            vk::CopyDescriptorSet::default()
                .src_set(set)
                .src_binding(0)
                .src_array_element(from)
                .dst_set(set)
                .dst_binding(0)
                .dst_array_element(to)
                .descriptor_count(n)
        };
        // Vulkan copies no overlapping ranges within a set: overlapping ones go in pieces no
        // longer than the distance, in the order that reads each slot before it is written.
        let gap = to.abs_diff(from);
        let copies: Vec<_> = if gap >= n {
            vec![one(to, from, n)]
        } else {
            let mut pieces: Vec<_> = (0..n)
                .step_by(gap as usize)
                .map(|k| one(to + k, from + k, gap.min(n - k)))
                .collect();
            if to > from {
                pieces.reverse();
            }
            pieces
        };
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        for c in copies {
            unsafe { self.device.raw.update_descriptor_sets(&[], &[c]) };
        }
    }
}

impl Region {
    /// `n` slots from `from` to `to`, overlapping or not (`memmove`).
    fn copy(&self, to: u32, from: u32, n: u32) {
        if n == 0 || to == from {
            return;
        }
        // SAFETY: slots of the region (the caller bounds them).
        unsafe {
            std::ptr::copy(
                self.at.add(from as usize * self.stride),
                self.at.add(to as usize * self.stride),
                n as usize * self.stride,
            )
        };
    }
}

impl HeapMemory {
    /// A buffer of heap memory with `views` view slots and `samplers` sampler slots, each
    /// region followed by the driver's reserved range, card memory the CPU writes where there
    /// is some (resizable BAR), else the system's.
    fn new(device: &Arc<Device>, mode: &HeapMode, views: u32, samplers: u32) -> Result<Self> {
        let p = &mode.props;
        let align = p
            .resource_heap_alignment
            .max(p.sampler_heap_alignment)
            .max(256);
        let view_bytes = u64::from(views) * u64::from(mode.view_stride);
        let view_reserved = p.min_resource_heap_reserved_range;
        let view_size = (view_bytes + view_reserved).next_multiple_of(align);
        let sampler_bytes = u64::from(samplers) * u64::from(mode.sampler_stride);
        // (the reserved range for embedded samplers: root signatures' static samplers are)
        let sampler_reserved = p.min_sampler_heap_reserved_range_with_embedded;
        let sampler_size = (sampler_bytes + sampler_reserved).next_multiple_of(align);
        // (room to align the first region's address by hand: buffers' addresses should be
        // aligned to the heaps', and need not be)
        let size = view_size + sampler_size + ZEROS + align;
        let info =
            device.shared_buffer(vk::BufferCreateInfo::default().size(size).usage(
                h::BUFFER_USAGE_DESCRIPTOR_HEAP | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            ));
        let d = &device.raw;
        let buffer =
            unsafe { d.create_buffer(&info, None) }.map_err(vk_err("vkCreateBuffer (heap)"))?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let types = &device.memory.memory_types[..device.memory.memory_type_count as usize];
        let mut memory = Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        for kind in [crate::HeapKind::CardUpload, crate::HeapKind::Upload] {
            let Some(t) = crate::memory::choose(types, req.memory_type_bits, 0, kind) else {
                continue;
            };
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(t)
                .push_next(&mut flags);
            memory = unsafe { d.allocate_memory(&info, None) };
            if memory.is_ok() {
                break;
            }
        }
        let memory = match memory {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(vk_err("vkAllocateMemory (heap)")(e));
            }
        };
        let mapped = unsafe {
            d.bind_buffer_memory(buffer, memory, 0)
                .and_then(|()| d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))
        };
        let mapped: *mut u8 = match mapped {
            Ok(p) => p.cast(),
            Err(e) => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(vk_err("vkMapMemory (heap)")(e));
            }
        };
        let base = unsafe {
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        let first = base.next_multiple_of(align);
        let skip = (first - base) as usize;
        let zeros = first + view_size + sampler_size;
        // SAFETY: the last `ZEROS` bytes counted in, within the mapping.
        unsafe {
            std::ptr::write_bytes(
                mapped.add(skip + (zeros - first) as usize),
                0,
                ZEROS as usize,
            )
        };
        let region = |at: u64, bytes: u64, size: u64, stride: u32, spare: u32| Region {
            // SAFETY: within the mapping (`size` was counted in).
            at: unsafe { mapped.add(skip + (at - first) as usize) },
            stride: stride as usize,
            bind: HeapBind {
                set: vk::DescriptorSet::null(),
                address: at,
                size,
                reserved: (bytes, size - bytes),
                spare,
                zeros,
            },
        };
        let views_region = region(first, view_bytes, view_size, mode.view_stride, views - 1);
        let samplers_region = region(
            first + view_size,
            sampler_bytes,
            sampler_size,
            mode.sampler_stride,
            samplers - 1,
        );
        // each kind's null view's bytes, from the driver
        let null_of = |kind: NullKind| {
            let mut null = vec![0u8; mode.view_stride as usize].into_boxed_slice();
            let info = h::ResourceDescriptorInfo {
                s_type: h::st::RESOURCE_DESCRIPTOR_INFO,
                p_next: std::ptr::null(),
                ty: kind.ty(),
                data: h::ResourceDescriptorData {
                    image: std::ptr::null(),
                },
            };
            let range = h::HostAddressRange {
                address: null.as_mut_ptr().cast(),
                size: null.len(),
            };
            // SAFETY: one description, one range of `null`.
            let r = unsafe { (mode.fns.write_resources)(d.handle(), 1, &info, &range) };
            (r == vk::Result::SUCCESS).then_some(null).ok_or(r)
        };
        let null = null_of(NullKind::Sampled).unwrap_or_else(|r| {
            tracing::warn!(
                ?r,
                "the null view's descriptor was not written: zeros stand in"
            );
            vec![0u8; mode.view_stride as usize].into_boxed_slice()
        });
        let nulls = NullKind::ALL.map(|k| {
            null_of(k).unwrap_or_else(|r| {
                tracing::warn!(?r, kind = ?k, "a null view's descriptor was not written: a sampled image's stands in");
                null.clone()
            })
        });
        let differ: Vec<_> = NullKind::ALL
            .iter()
            .zip(&nulls)
            .filter(|(_, n)| **n != null)
            .map(|(k, _)| format!("{k:?}"))
            .collect();
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "descriptor heaps: the null views whose bytes are not a sampled image's: {}",
                if differ.is_empty() {
                    "none".to_string()
                } else {
                    differ.join(", ")
                }
            )
        });
        let notes = crate::addresses::on().then(|| {
            let notes = Arc::new(Notes {
                at: views_region.at as usize,
                stride: views_region.stride,
                slots: views,
                what: Mutex::new(vec![None; views as usize + 1]),
            });
            let mut all = NOTES.lock().unwrap_or_else(|e| e.into_inner());
            all.retain(|n| n.strong_count() > 0);
            all.push(Arc::downgrade(&notes));
            notes
        });
        Ok(Self {
            buffer,
            memory,
            views: views_region,
            samplers: samplers_region,
            null,
            nulls,
            notes,
        })
    }

    /// Slot `slot` of the view region as `view` describes.
    fn write_view(&self, device: &Device, slot: u32, view: &View) {
        if let Some(n) = &self.notes {
            n.note(slot, || told(view));
        }
        let range: h::DeviceAddressRange;
        let (ty, data) = match view {
            View::Null | View::NullOf(_) => {
                let null = match view {
                    &View::NullOf(k) => &self.nulls[k as usize],
                    _ => &self.null,
                };
                // SAFETY: a slot of the region (the caller bounds it); the null's bytes, a
                // slot's size at most.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        null.as_ptr(),
                        self.views.at.add(slot as usize * self.views.stride),
                        null.len(),
                    )
                };
                return;
            }
            View::Sampled(v) | View::Storage(v) => {
                self.write_image(
                    device,
                    slot,
                    v.create_info(),
                    v.min_lod(),
                    matches!(view, View::Storage(_)),
                );
                return;
            }
            &View::Image {
                image,
                ref desc,
                storage,
            } => {
                self.write_image(
                    device,
                    slot,
                    crate::view::info_of(image, desc),
                    desc.min_lod,
                    storage,
                );
                return;
            }
            &View::Texel {
                format,
                address,
                range,
                storage,
            } => {
                self.write_texel(device, slot, format, address, range, storage);
                return;
            }
            View::UniformTexel(v) | View::StorageTexel(v) => {
                let storage = matches!(view, View::StorageTexel(_));
                self.write_texel(device, slot, v.format, v.address, v.range, storage);
                return;
            }
            View::Bytes {
                address,
                offset,
                range: bytes,
                ..
            } => {
                range = h::DeviceAddressRange {
                    address: address + offset,
                    size: *bytes,
                };
                (
                    vk::DescriptorType::STORAGE_BUFFER,
                    h::ResourceDescriptorData {
                        address_range: &raw const range,
                    },
                )
            }
            View::Structure(s) => {
                range = h::DeviceAddressRange {
                    address: s.address,
                    size: 0,
                };
                (
                    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                    h::ResourceDescriptorData {
                        address_range: &raw const range,
                    },
                )
            }
        };
        self.encode(device, slot, ty, data);
    }

    /// Slot `slot` of the view region as an image descriptor of the view `info` describes (its
    /// usage, and its least level of detail `min_lod` where above 0, added here): no Vulkan
    /// view is made.
    fn write_image(
        &self,
        device: &Device,
        slot: u32,
        mut info: vk::ImageViewCreateInfo<'static>,
        min_lod: f32,
        storage: bool,
    ) {
        let (usage, ty) = if storage {
            (
                vk::ImageUsageFlags::STORAGE,
                vk::DescriptorType::STORAGE_IMAGE,
            )
        } else {
            (
                vk::ImageUsageFlags::SAMPLED,
                vk::DescriptorType::SAMPLED_IMAGE,
            )
        };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let lod = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(min_lod);
        if min_lod > 0.0 && !storage && device.caps.min_lod {
            usage.p_next = (&raw const lod).cast();
        }
        info.p_next = (&raw const usage).cast();
        let image = h::ImageDescriptorInfo {
            s_type: h::st::IMAGE_DESCRIPTOR_INFO,
            p_next: std::ptr::null(),
            p_view: (&raw const info).cast(),
            layout: vk::ImageLayout::GENERAL,
        };
        self.encode(
            device,
            slot,
            ty,
            h::ResourceDescriptorData {
                image: &raw const image,
            },
        );
    }

    /// Slot `slot` of the view region as a typed buffer descriptor of `range` bytes at
    /// `address` as `format`: no Vulkan view is made.
    fn write_texel(
        &self,
        device: &Device,
        slot: u32,
        format: vk::Format,
        address: u64,
        range: u64,
        storage: bool,
    ) {
        let texel = h::TexelBufferDescriptorInfo {
            s_type: h::st::TEXEL_BUFFER_DESCRIPTOR_INFO,
            p_next: std::ptr::null(),
            format,
            address_range: h::DeviceAddressRange {
                address,
                size: range,
            },
        };
        let ty = if storage {
            vk::DescriptorType::STORAGE_TEXEL_BUFFER
        } else {
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER
        };
        self.encode(
            device,
            slot,
            ty,
            h::ResourceDescriptorData {
                texel_buffer: &raw const texel,
            },
        );
    }

    /// Writes one resource descriptor of type `ty` into view slot `slot`.
    fn encode(
        &self,
        device: &Device,
        slot: u32,
        ty: vk::DescriptorType,
        data: h::ResourceDescriptorData,
    ) {
        let dst = h::HostAddressRange {
            // SAFETY: a slot of the region (the caller bounds it).
            address: unsafe { self.views.at.add(slot as usize * self.views.stride) }.cast(),
            size: self.views.stride,
        };
        let info = h::ResourceDescriptorInfo {
            s_type: h::st::RESOURCE_DESCRIPTOR_INFO,
            p_next: std::ptr::null(),
            ty,
            data,
        };
        // SAFETY: one description, whose pointers are to the caller's locals, alive through the
        // call, and one range in the heap's mapping.
        let r = unsafe {
            (device.heap_mode().fns.write_resources)(device.raw.handle(), 1, &info, &dst)
        };
        if r != vk::Result::SUCCESS {
            tracing::warn!(?r, slot, ?ty, "a view descriptor was not written");
        }
    }
}

impl Drop for DescriptorHeaps {
    fn drop(&mut self) {
        unsafe {
            if let Some(m) = &self.memory {
                self.device.raw.destroy_buffer(m.buffer, None);
                self.device.raw.unmap_memory(m.memory);
                self.device.raw.free_memory(m.memory, None);
                return;
            }
            self.device.raw.destroy_descriptor_pool(self.pool, None);
            self.device
                .raw
                .destroy_descriptor_set_layout(self.view_layout, None);
            self.device
                .raw
                .destroy_descriptor_set_layout(self.sampler_layout, None);
        }
    }
}
