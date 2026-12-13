//! Root signatures as pipeline layouts, in the shape the translated programs bind
//! (`larp_shader::emit::translate_spirv`):
//!
//! - set 0: binding 0, the user data (`b0, space0`) of every stage but the pixel stage, and
//!   binding 1, the pixel stage's (D3D12 gives each stage a root parameter of its own), dynamic
//!   uniform buffers: one set per ring buffer, bound per draw at the draw's offsets; binding
//!   768 + n, static sampler n;
//! - set 1, push descriptors: root CBV n at binding n, root SRV (or ray-tracing structure) n at
//!   256 + n, root UAV n at 512 + n, as D3D12's root views are set per draw;
//! - in both sets the pixel stage's registers (but its user data) [`PIXEL_SHIFT`] further on;
//! - set 2, the view heap; set 3, the sampler heap ([`crate::DescriptorHeaps`]).
//!
//! With descriptor heaps (`VK_EXT_descriptor_heap`) there are no sets: the same bindings are
//! mapped ([`RootHeap`]) onto push data and the bound heaps, so the programs are unchanged.
//! Push data holds the user data's card addresses (each stage's, 8 bytes each) and then one
//! 8-byte entry per set-1 binding: a buffer's or a structure's card address (D3D12's root views
//! are addresses), or an image's, texel buffer's or sampler's slot in the bound heap. Static
//! samplers are embedded in the programs. Set 2 and set 3 read the heaps from their start.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::descriptor::DescriptorHeaps;
use crate::device::Device;
use crate::error::{Result, vk_err};

/// Binding of register 0 of each class in sets 0 and 1.
pub const SHIFT_CBV: u32 = 0;
pub const SHIFT_SRV: u32 = 256;
pub const SHIFT_UAV: u32 = 512;
pub const SHIFT_SAMPLER: u32 = 768;
/// What the pixel stage adds to the binding of each of its registers in sets 0 and 1 but its
/// user data's: D3D12 gives each stage root parameters of its own, on the same registers, and
/// Vulkan's bindings are seen by every stage.
pub const PIXEL_SHIFT: u32 = 1024;

/// What a root signature holds, as the translation of a program reports it
/// (`larp_shader::emit::HostShader`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct RootShape {
    /// The user data's bytes (a multiple of 16; 0 for none).
    pub user_data_bytes: u32,
    /// Static samplers, `s<n>` at position n.
    pub static_samplers: Vec<vk::Sampler>,
    /// Root parameters read as CBVs, SRVs (raw buffers), UAVs (raw buffers) and ray-tracing
    /// structures.
    pub cbvs: Vec<u8>,
    pub srvs: Vec<u8>,
    pub uavs: Vec<u8>,
    pub structures: Vec<u8>,
    /// The pixel stage's user data's bytes (set 0, binding 1; 0 for the size of the others').
    pub pixel_user_data_bytes: u32,
    /// Further bindings of set 1, pushed per draw ([`crate::List::set_root_pushed`]): the
    /// layer's own programs' tables and root views by register, of any descriptor type.
    pub pushed: Vec<(u32, vk::DescriptorType)>,
    /// Further static samplers of set 0, by binding (the pixel stage's at
    /// `PIXEL_SHIFT + SHIFT_SAMPLER + n`).
    pub samplers_at: Vec<(u32, vk::Sampler)>,
    /// Bindings of set 1 whose storage buffers and ray-tracing structures come from a heap's
    /// slots (a table's): with descriptor heaps they are pushed as the slot's index
    /// ([`Pushed::Slot`]) and read through its descriptor, bounds-checked as D3D12's views are
    /// (and null where the slot is); others of those types are pushed by address.
    pub indexed: Vec<u32>,
}

/// A descriptor pushed to set 1 ([`crate::List::set_root_pushed`]).
#[derive(Debug, Clone, Copy)]
pub enum Pushed {
    /// Bytes `offset..offset + range` of a buffer (uniform or storage) whose first byte is at
    /// card address `address`.
    Buffer {
        buffer: vk::Buffer,
        address: u64,
        offset: u64,
        range: u64,
    },
    /// An image view in a layout (sampled or storage).
    Image(vk::ImageView, vk::ImageLayout),
    Sampler(vk::Sampler),
    /// A texel buffer view (uniform or storage).
    Texel(vk::BufferView),
    /// A ray-tracing structure and its card address.
    Structure(vk::AccelerationStructureKHR, u64),
    /// With descriptor heaps: the descriptor in this slot of the bound heap of the binding's
    /// kind (views or samplers); `u32::MAX` for the heap's spare slot (a null view, a default
    /// sampler). Read as a null descriptor without them.
    Slot(u32),
}

/// A root layout's bindings mapped onto push data and the heaps (with descriptor heaps).
pub(crate) struct RootHeap {
    pub mappings: Box<[crate::heapapi::SetAndBindingMapping]>,
    /// Each set-1 binding, the offset of its entry in push data, and what the entry holds,
    /// sorted by binding.
    pub pushed: Box<[(u32, u32, Word)]>,
    /// The bytes of push data the layout reads.
    pub push_bytes: u32,
}

/// What a set-1 entry of push data holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Word {
    /// A card address (a buffer's or a structure's).
    Address,
    /// A slot of the view heap.
    View,
    /// A slot of the sampler heap.
    Sampler,
}

impl Word {
    /// The entry of a null descriptor with `views` and `samplers` bound: their zeros, or their
    /// spare slot.
    pub(crate) fn null(
        self,
        views: &crate::descriptor::HeapBind,
        samplers: &crate::descriptor::HeapBind,
    ) -> u64 {
        match self {
            Self::Address => views.zeros,
            Self::View => u64::from(views.spare),
            Self::Sampler => u64::from(samplers.spare),
        }
    }
}

/// Where each stage's user data address is in push data.
pub(crate) const PUSH_USER: [u32; 2] = [0, 8];
/// Where set 1's entries begin in push data, 8 bytes each.
const PUSH_SET1: u32 = 16;

/// Whether set-1 descriptors of type `ty` are pushed as card addresses (else as heap slots).
pub(crate) fn pushed_as_address(ty: vk::DescriptorType) -> bool {
    use vk::DescriptorType as T;
    matches!(
        ty,
        T::UNIFORM_BUFFER
            | T::STORAGE_BUFFER
            | T::UNIFORM_BUFFER_DYNAMIC
            | T::STORAGE_BUFFER_DYNAMIC
            | T::ACCELERATION_STRUCTURE_KHR
    )
}

pub struct RootLayout {
    device: Arc<Device>,
    pub shape: RootShape,
    pub set0_layout: vk::DescriptorSetLayout,
    pub set1_layout: vk::DescriptorSetLayout,
    pub layout: vk::PipelineLayout,
    /// Set 0 for each ring buffer the user data is read from ([`RootLayout::user_set`]).
    user_sets: Arc<Mutex<UserSets>>,
    /// Set 0's static samplers, which its pools hold descriptors for as well.
    set0_samplers: u32,
    /// With descriptor heaps, the mappings (and no sets nor pipeline layout).
    pub(crate) heap: Option<RootHeap>,
}

/// A root layout's sets 0, by the ring buffer each reads; the pools they are from (each twice
/// the last's sets); and the sets of rings destroyed since, written again for the next ring.
/// A ring's set goes when its buffer does ([`crate::Device::ring_gone`]): Vulkan gives a new
/// buffer the handle of one destroyed, and a set found by that handle would read the old
/// buffer's freed memory.
#[derive(Default)]
pub(crate) struct UserSets {
    sets: HashMap<vk::Buffer, vk::DescriptorSet>,
    pools: Vec<vk::DescriptorPool>,
    spare: Vec<vk::DescriptorSet>,
}

impl UserSets {
    /// `ring` is destroyed: its set is spare.
    pub(crate) fn forget(&mut self, ring: vk::Buffer) {
        if let Some(set) = self.sets.remove(&ring) {
            self.spare.push(set);
        }
    }
}

/// The sets of a root layout's first pool of user data sets.
const FIRST_RINGS: u32 = 4;

impl RootLayout {
    pub fn new(device: &Arc<Device>, heaps: &DescriptorHeaps, shape: RootShape) -> Result<Self> {
        Self::with_layouts(device, heaps.view_layout, heaps.sampler_layout, shape)
    }

    /// [`RootLayout::new`] with the heaps' set layouts (any heap's: they are alike).
    pub fn with_layouts(
        device: &Arc<Device>,
        view_layout: vk::DescriptorSetLayout,
        sampler_layout: vk::DescriptorSetLayout,
        shape: RootShape,
    ) -> Result<Self> {
        let all = vk::ShaderStageFlags::ALL;
        let mut set0: Vec<_> = (0..2)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .descriptor_count(1)
                    .stage_flags(all)
            })
            .collect();
        for (n, s) in shape.static_samplers.iter().enumerate() {
            set0.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(SHIFT_SAMPLER + n as u32)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(all)
                    .immutable_samplers(std::slice::from_ref(s)),
            );
        }
        for (binding, s) in &shape.samplers_at {
            if !set0.iter().any(|b| b.binding == *binding) {
                set0.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(*binding)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(all)
                        .immutable_samplers(std::slice::from_ref(s)),
                );
            }
        }
        let set0_samplers = (set0.len() - 2) as u32;
        if device.heap.is_some() {
            let samplers: Vec<(u32, vk::Sampler)> = set0[2..]
                .iter()
                // SAFETY: set 0's sampler bindings each have one immutable sampler.
                .map(|b| (b.binding, unsafe { *b.p_immutable_samplers }))
                .collect();
            return Self::with_heaps(device, shape, &samplers);
        }
        let one = |binding: u32, ty| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(all)
        };
        let mut set1: Vec<_> = shape
            .cbvs
            .iter()
            .map(|&r| one(SHIFT_CBV + u32::from(r), vk::DescriptorType::UNIFORM_BUFFER))
            .collect();
        set1.extend(
            shape
                .srvs
                .iter()
                .map(|&r| one(SHIFT_SRV + u32::from(r), vk::DescriptorType::STORAGE_BUFFER)),
        );
        set1.extend(shape.structures.iter().map(|&r| {
            one(
                SHIFT_SRV + u32::from(r),
                vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            )
        }));
        set1.extend(
            shape
                .uavs
                .iter()
                .map(|&r| one(SHIFT_UAV + u32::from(r), vk::DescriptorType::STORAGE_BUFFER)),
        );
        for &(binding, ty) in &shape.pushed {
            if !set1.iter().any(|b| b.binding == binding) {
                set1.push(one(binding, ty));
            }
        }
        let make = |bindings: &[vk::DescriptorSetLayoutBinding], flags| {
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(flags)
                .bindings(bindings);
            unsafe { device.raw.create_descriptor_set_layout(&info, None) }
                .map_err(vk_err("vkCreateDescriptorSetLayout"))
        };
        if set1.len() > device.max_push_descriptors as usize {
            return Err(crate::Error::Other(format!(
                "a root signature's programs push {} descriptors, the device {} at most",
                set1.len(),
                device.max_push_descriptors
            )));
        }
        let set0_layout = make(&set0, vk::DescriptorSetLayoutCreateFlags::empty())?;
        let set1_layout = match make(
            &set1,
            vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR,
        ) {
            Ok(l) => l,
            Err(e) => {
                unsafe { device.raw.destroy_descriptor_set_layout(set0_layout, None) };
                return Err(e);
            }
        };
        let sets = [set0_layout, set1_layout, view_layout, sampler_layout];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
        let layout = match unsafe { device.raw.create_pipeline_layout(&info, None) } {
            Ok(x) => x,
            Err(e) => {
                unsafe {
                    device.raw.destroy_descriptor_set_layout(set0_layout, None);
                    device.raw.destroy_descriptor_set_layout(set1_layout, None);
                }
                return Err(vk_err("vkCreatePipelineLayout")(e));
            }
        };
        Ok(Self {
            device: device.clone(),
            shape,
            set0_layout,
            set1_layout,
            layout,
            user_sets: Arc::default(),
            set0_samplers,
            heap: None,
        })
    }

    /// The layout with descriptor heaps: set 0's static samplers (each binding's) embedded,
    /// set 1's bindings in push data.
    fn with_heaps(
        device: &Arc<Device>,
        shape: RootShape,
        static_samplers: &[(u32, vk::Sampler)],
    ) -> Result<Self> {
        use crate::heapapi::SetAndBindingMapping as M;
        let mode = device.heap_mode();
        let mut mappings = vec![
            M::push_address(0, 0, PUSH_USER[0]),
            M::push_address(0, 1, PUSH_USER[1]),
            M::constant(2, 0, 0, mode.view_stride, None),
            M::constant(3, 0, 0, mode.sampler_stride, None),
        ];
        if !static_samplers.is_empty() {
            let mut embedded = mode.embedded.lock().unwrap_or_else(|e| e.into_inner());
            let before = embedded.len();
            for &(binding, sampler) in static_samplers {
                let Some(desc) = device.sampler_desc(sampler) else {
                    continue;
                };
                // One create info a sampler for the device's life, whichever layouts embed it
                // (boxed before its chain is linked: the mappings point into the box).
                // (linked once, when made: other layouts' pipelines may be reading it)
                let at: *const vk::SamplerCreateInfo<'static> = match embedded.entry(sampler) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut().linked(),
                    std::collections::hash_map::Entry::Vacant(e) => e
                        .insert(Box::new(
                            device.sampler_info(&desc, crate::sampler::Border::Standard)?,
                        ))
                        .info(),
                };
                // SAFETY: the box is kept with the device, which outlives its layouts, and its
                // contents do not move.
                mappings.push(M::constant(0, binding, 0, 0, Some(unsafe { &*at })));
            }
            let most = mode.props.max_descriptor_heap_embedded_samplers as usize;
            if before <= most && embedded.len() > most {
                tracing::warn!(
                    distinct = embedded.len(),
                    most,
                    "static samplers: more distinct ones embedded in programs than the device takes"
                );
            }
        }
        let mut set1: Vec<(u32, vk::DescriptorType)> = Vec::new();
        let mut add = |binding: u32, ty| {
            if !set1.iter().any(|b| b.0 == binding) {
                set1.push((binding, ty));
            }
        };
        for &r in &shape.cbvs {
            add(SHIFT_CBV + u32::from(r), vk::DescriptorType::UNIFORM_BUFFER);
        }
        for &r in &shape.srvs {
            add(SHIFT_SRV + u32::from(r), vk::DescriptorType::STORAGE_BUFFER);
        }
        for &r in &shape.structures {
            add(
                SHIFT_SRV + u32::from(r),
                vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            );
        }
        for &r in &shape.uavs {
            add(SHIFT_UAV + u32::from(r), vk::DescriptorType::STORAGE_BUFFER);
        }
        for &(binding, ty) in &shape.pushed {
            add(binding, ty);
        }
        let push_bytes = PUSH_SET1 + 8 * set1.len() as u32;
        if u64::from(push_bytes) > mode.props.max_push_data_size {
            return Err(crate::Error::Other(format!(
                "a root signature's programs push {} descriptors: {push_bytes} bytes of push \
                 data, the device {} at most",
                set1.len(),
                mode.props.max_push_data_size
            )));
        }
        let mut pushed: Vec<(u32, u32, Word)> = set1
            .iter()
            .enumerate()
            .map(|(i, &(binding, ty))| {
                let at = PUSH_SET1 + 8 * i as u32;
                let indexed = matches!(
                    ty,
                    vk::DescriptorType::STORAGE_BUFFER
                        | vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
                ) && shape.indexed.contains(&binding);
                let word = if pushed_as_address(ty) && !indexed {
                    Word::Address
                } else if ty == vk::DescriptorType::SAMPLER {
                    Word::Sampler
                } else {
                    Word::View
                };
                mappings.push(match word {
                    Word::Address => M::push_address(1, binding, at),
                    Word::Sampler => M::push_index(1, binding, at, mode.sampler_stride),
                    Word::View => M::push_index(1, binding, at, mode.view_stride),
                });
                (binding, at, word)
            })
            .collect();
        // (by binding, for the lookup at each push)
        pushed.sort_unstable_by_key(|e| e.0);
        let pushed = pushed.into_boxed_slice();
        Ok(Self {
            device: device.clone(),
            shape,
            set0_layout: vk::DescriptorSetLayout::null(),
            set1_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            user_sets: Arc::default(),
            set0_samplers: 0,
            heap: Some(RootHeap {
                mappings: mappings.into_boxed_slice(),
                pushed,
                push_bytes,
            }),
        })
    }

    /// Set 0 with the user data read from `ring` (made once per ring buffer, while it lives);
    /// each draw binds it at the offset of its user data.
    pub fn user_set(&self, ring: vk::Buffer) -> Result<vk::DescriptorSet> {
        let mut held = self.user_sets.lock().unwrap_or_else(|e| e.into_inner());
        let UserSets { sets, pools, spare } = &mut *held;
        if let Some(&s) = sets.get(&ring) {
            return Ok(s);
        }
        let layouts = [self.set0_layout];
        let allocate = |pool| {
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            unsafe { self.device.raw.allocate_descriptor_sets(&info) }.map(|s| s[0])
        };
        // (a spare set's ring is destroyed, so no list that may still run reads the set)
        let set = match spare
            .pop()
            .map(Ok)
            .or_else(|| pools.last().map(|&p| allocate(p)))
        {
            Some(Ok(set)) => set,
            Some(Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL))
            | None => {
                let n = FIRST_RINGS << pools.len().min(16);
                // (immutable samplers take a pool's sampler descriptors too)
                let sizes = [
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                        descriptor_count: 2 * n,
                    },
                    vk::DescriptorPoolSize {
                        ty: vk::DescriptorType::SAMPLER,
                        descriptor_count: self.set0_samplers * n,
                    },
                ];
                let sizes = if self.set0_samplers == 0 {
                    &sizes[..1]
                } else {
                    &sizes[..]
                };
                let info = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(n)
                    .pool_sizes(sizes);
                let pool = unsafe { self.device.raw.create_descriptor_pool(&info, None) }
                    .map_err(vk_err("vkCreateDescriptorPool"))?;
                pools.push(pool);
                allocate(pool).map_err(vk_err("vkAllocateDescriptorSets"))?
            }
            Some(Err(e)) => return Err(vk_err("vkAllocateDescriptorSets")(e)),
        };
        let range = |bytes: u32| u64::from(bytes.max(16));
        let others = range(self.shape.user_data_bytes);
        let pixel = if self.shape.pixel_user_data_bytes == 0 {
            others
        } else {
            range(self.shape.pixel_user_data_bytes)
        };
        let buffers = [others, pixel].map(|range| {
            [vk::DescriptorBufferInfo::default()
                .buffer(ring)
                .offset(0)
                .range(range)]
        });
        let writes: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                    .buffer_info(buffer)
            })
            .collect();
        unsafe { self.device.raw.update_descriptor_sets(&writes, &[]) };
        sets.insert(ring, set);
        drop(held);
        self.device.ring_used(ring, &self.user_sets);
        Ok(set)
    }
}

impl Drop for RootLayout {
    fn drop(&mut self) {
        unsafe {
            let held = self.user_sets.lock().unwrap_or_else(|e| e.into_inner());
            for &pool in &held.pools {
                self.device.raw.destroy_descriptor_pool(pool, None);
            }
            self.device.raw.destroy_pipeline_layout(self.layout, None);
            self.device
                .raw
                .destroy_descriptor_set_layout(self.set0_layout, None);
            self.device
                .raw
                .destroy_descriptor_set_layout(self.set1_layout, None);
        }
    }
}
