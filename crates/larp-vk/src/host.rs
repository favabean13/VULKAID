//! Heaps over the process's own memory: D3D12's `OpenExistingHeapFromAddress` and
//! `OpenExistingHeapFromFileMapping` (`larp-gpu`'s `inplace`, the title's pages read by the card
//! where they lie), through `VK_EXT_external_memory_host`.
//!
//! Vulkan imports memory by its address, so a section of the title's is imported through a view
//! of it ([`Heap::from_host`]): the view's pages must stay mapped, at that address, while the
//! heap lives. The address and the length must be multiples of [`Device::host_alignment`].
//!
//! As in D3D12, only buffers are placed in such a heap ([`crate::Buffer::placed`] makes them with
//! the external memory the import needs); its bytes are seen by the CPU at the address imported
//! ([`Heap::mapped`]), as coherent memory.

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};
use crate::memory::{Heap, HeapKind, buffer_usage};

const HOST: vk::ExternalMemoryHandleTypeFlags =
    vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;

impl Device {
    /// The alignment an imported address and length must have
    /// (`minImportedHostPointerAlignment`); none without `VK_EXT_external_memory_host`.
    pub fn host_alignment(&self) -> Option<u64> {
        if !self.caps.external_memory_host {
            return None;
        }
        let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical, &mut props)
        };
        Some(host.min_imported_host_pointer_alignment.max(1))
    }
}

impl Heap {
    /// `OpenExistingHeapFromAddress`: the `size` bytes of the process's memory at `at`, as a
    /// heap buffers can be placed in.
    ///
    /// # Safety
    ///
    /// `at..at + size` must be memory of the process's own (not a mapping of a device's), mapped
    /// readable and writable, and stay so, at that address, until the heap and every buffer
    /// placed in it are gone and no queue's work reads or writes them.
    pub unsafe fn from_host(device: &Arc<Device>, at: *mut u8, size: u64) -> Result<Arc<Self>> {
        let align = device
            .host_alignment()
            .ok_or_else(|| Error::Other("the device cannot import the process's memory".into()))?;
        if !(at as u64).is_multiple_of(align) || !size.is_multiple_of(align) || size == 0 {
            return Err(Error::Other(format!(
                "{size} bytes at {at:p} to import, not multiples of {align}"
            )));
        }
        let ext = ash::ext::external_memory_host::Device::new(&device.instance, &device.raw);
        let mut pointer = vk::MemoryHostPointerPropertiesEXT::default();
        unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                device.raw.handle(),
                HOST,
                at.cast_const().cast(),
                &mut pointer,
            )
        }
        .result()
        .map_err(vk_err("vkGetMemoryHostPointerPropertiesEXT"))?;
        // The memory types a buffer made for it can use too.
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(HOST);
        let probe = device
            .shared_buffer(
                vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(buffer_usage(device)),
            )
            .push_next(&mut external);
        let info = vk::DeviceBufferMemoryRequirements::default().create_info(&probe);
        let mut req = vk::MemoryRequirements2::default();
        unsafe {
            device
                .raw
                .get_device_buffer_memory_requirements(&info, &mut req)
        };
        let bits = pointer.memory_type_bits & req.memory_requirements.memory_type_bits;
        use vk::MemoryPropertyFlags as F;
        let memory_type = [
            F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED,
            F::HOST_VISIBLE | F::HOST_COHERENT,
            F::empty(),
        ]
        .into_iter()
        .find_map(|f| device.memory_type(bits, f))
        .ok_or_else(|| Error::Other("no memory type imports the process's memory".into()))?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(HOST)
            .host_pointer(at.cast());
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type)
            .push_next(&mut import)
            .push_next(&mut flags);
        let raw = unsafe { device.raw.allocate_memory(&info, None) }
            .map_err(vk_err("vkAllocateMemory (imported)"))?;
        Ok(Arc::new(Self {
            device: device.clone(),
            raw,
            size,
            kind: HeapKind::Upload,
            memory_type,
            mapped: at,
            imported: true,
            // (the title's memory, never zeroed)
            zero: Vec::new(),
        }))
    }
}
