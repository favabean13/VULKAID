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
}

/// A descriptor pushed to set 1 ([`crate::List::set_root_pushed`]).
#[derive(Debug, Clone, Copy)]
pub enum Pushed {
    /// Bytes `offset..offset + range` of a buffer (uniform or storage).
    Buffer(vk::Buffer, u64, u64),
    /// An image view in a layout (sampled or storage).
    Image(vk::ImageView, vk::ImageLayout),
    Sampler(vk::Sampler),
    /// A texel buffer view (uniform or storage).
    Texel(vk::BufferView),
    Structure(vk::AccelerationStructureKHR),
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
