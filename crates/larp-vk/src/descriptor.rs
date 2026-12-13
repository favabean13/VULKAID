//! D3D12's shader-visible descriptor heaps, indexed directly by the programs (SM 6.6's
//! `ResourceDescriptorHeap` and `SamplerDescriptorHeap`, which the translated programs read as
//! set 2 and set 3, binding 0).
//!
//! The view heap is one array of mutable descriptors (`VK_EXT_mutable_descriptor_type`): a
//! slot holds whatever kind of view the title made there, as a D3D12 slot does, and each
//! program reads the slot as the kind it declares. Writes and copies are allowed while lists
//! that read the heap are recorded or running (update-after-bind), as they are on D3D12.
//!
//! shortcut: updates take a lock (Vulkan has a descriptor set updated by one thread at a time);
//! `VK_EXT_descriptor_buffer` would let threads write slots apart.

use std::sync::{Arc, Mutex};

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};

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

/// What a view heap slot holds: a D3D12 SRV, UAV or a null view.
#[derive(Debug, Clone, Copy)]
pub enum View {
    /// A null view: reads give zeros, writes are dropped (`robustness2`'s null descriptors).
    Null,
    /// A texture SRV.
    Sampled(vk::ImageView),
    /// A texture UAV.
    Storage(vk::ImageView),
    /// A typed buffer SRV.
    UniformTexel(vk::BufferView),
    /// A typed buffer UAV.
    StorageTexel(vk::BufferView),
    /// A raw or structured buffer SRV or UAV: bytes `offset..offset + range` of `buffer`.
    Bytes {
        buffer: vk::Buffer,
        offset: u64,
        range: u64,
    },
    /// A ray-tracing structure (an SRV of `RAYTRACING_ACCELERATION_STRUCTURE`).
    Structure(vk::AccelerationStructureKHR),
}

pub struct DescriptorHeaps {
    device: Arc<Device>,
    pub view_layout: vk::DescriptorSetLayout,
    pub sampler_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pub view_set: vk::DescriptorSet,
    pub sampler_set: vk::DescriptorSet,
    pub views: u32,
    pub samplers: u32,
    lock: Mutex<()>,
}

/// Samplers a pipeline layout keeps beside a sampler heap's for its static ones.
const STATIC_SAMPLERS_ROOM: u32 = 2048;

impl DescriptorHeaps {
    /// A view heap of `views` slots and a sampler heap of `samplers`. More than the device
    /// allows in one set updated after binding ([`Self::most_views`], [`Self::most_samplers`])
    /// is refused, as D3D12 refuses a shader-visible heap past its limit: callers size their
    /// heaps by what is made (`larp-gpu` asks for 2^21 views, then for 1,000,000).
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
            lock: Mutex::new(()),
        };
        // every slot starts null, as a D3D12 heap's reads of unwritten slots are taken to be
        // (the title's are not defined; ours read zeros)
        heaps.null_views(0, views);
        Ok(heaps)
    }

    /// The most view slots one set may have on `device`: a mutable slot counts against the
    /// limit of every kind it may hold.
    pub fn most_views(device: &Device) -> u32 {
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

    /// The most samplers a sampler heap may hold: what the device takes in one set updated
    /// after binding, less room for a root signature's static samplers, which a pipeline
    /// layout counts with the heap's (D3D12 allows 2032).
    pub fn most_samplers(device: &Device) -> u32 {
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
    pub fn write_view(&self, slot: u32, view: View) {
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
            View::Sampled(v) => {
                images = image(v, vk::ImageLayout::GENERAL);
                write
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&images)
            }
            View::Storage(v) => {
                images = image(v, vk::ImageLayout::GENERAL);
                write
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&images)
            }
            View::UniformTexel(v) => {
                texels = [v];
                write
                    .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                    .texel_buffer_view(&texels)
            }
            View::StorageTexel(v) => {
                texels = [v];
                write
                    .descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER)
                    .texel_buffer_view(&texels)
            }
            View::Bytes {
                buffer,
                offset,
                range,
            } => {
                buffers = [vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(offset)
                    .range(range)];
                write
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffers)
            }
            View::Structure(s) => {
                structures = [s];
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

    /// Null views in slots `from..from + n`.
    pub fn null_views(&self, from: u32, n: u32) {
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
        self.copy(self.view_set, to, from, n);
    }

    /// `CopyDescriptorsSimple` within the sampler heap.
    pub fn copy_samplers(&self, to: u32, from: u32, n: u32) {
        self.copy(self.sampler_set, to, from, n);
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

impl Drop for DescriptorHeaps {
    fn drop(&mut self) {
        unsafe {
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
