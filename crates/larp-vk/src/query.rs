//! Query heaps: occlusion and timestamps, resolved into buffers as D3D12's are.
//!
//! Vulkan's queries must be reset before each use, where D3D12's need not: a heap is reset when
//! it is made, and each range again right after it is resolved, so that a query is ready to use
//! again whenever D3D12's would be. Occlusion queries begin and end outside rendering passes (a
//! list closes its pass first), so that they may span passes and barriers as D3D12's may.

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::error::{Result, vk_err};
use crate::list::List;
use crate::memory::Buffer;

/// `D3D12_QUERY_HEAP_TYPE` (and the query type used in it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryKind {
    /// Samples that passed (`OCCLUSION`).
    Occlusion,
    /// Whether any passed (`BINARY_OCCLUSION`). Vulkan answers with a count that is nonzero when
    /// any did, not with 1: the caller reads nonzero as 1 (as `larp-gpu`'s title queries, whose
    /// answers are summed on the CPU, do).
    BinaryOcclusion,
    Timestamp,
}

pub struct QueryHeap {
    device: Arc<Device>,
    pub raw: vk::QueryPool,
    pub kind: QueryKind,
    pub count: u32,
}

impl QueryHeap {
    /// `CreateQueryHeap`.
    pub fn new(device: &Arc<Device>, kind: QueryKind, count: u32) -> Result<Self> {
        let ty = match kind {
            QueryKind::Occlusion | QueryKind::BinaryOcclusion => vk::QueryType::OCCLUSION,
            QueryKind::Timestamp => vk::QueryType::TIMESTAMP,
        };
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(ty)
            .query_count(count);
        let raw = unsafe { device.raw.create_query_pool(&info, None) }
            .map_err(vk_err("vkCreateQueryPool"))?;
        unsafe { device.raw.reset_query_pool(raw, 0, count) };
        Ok(Self {
            device: device.clone(),
            raw,
            kind,
            count,
        })
    }
}

impl Drop for QueryHeap {
    fn drop(&mut self) {
        unsafe { self.device.raw.destroy_query_pool(self.raw, None) };
    }
}

impl Device {
    /// `GetTimestampFrequency`: timestamp ticks a second.
    pub fn timestamp_frequency(&self) -> u64 {
        (1e9 / f64::from(self.props.limits.timestamp_period.max(f32::MIN_POSITIVE))) as u64
    }

    /// `GetClockCalibration`: the card's timestamp clock (in the ticks of
    /// [`Device::timestamp_frequency`]) and the CPU's (`QueryPerformanceCounter`'s ticks on
    /// Windows, `CLOCK_MONOTONIC`'s nanoseconds elsewhere), read together. None where the
    /// device has no calibrated timestamps of both.
    pub fn clock_calibration(&self) -> Option<(u64, u64)> {
        let clock = self.clock.as_ref()?;
        let infos = [
            vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
            vk::CalibratedTimestampInfoKHR::default().time_domain(clock.host),
        ];
        let (mut stamps, mut deviation) = ([0u64; 2], 0u64);
        // SAFETY: the device's function, two infos and two places.
        let r = unsafe {
            (clock.get)(
                self.raw.handle(),
                2,
                infos.as_ptr(),
                stamps.as_mut_ptr(),
                &mut deviation,
            )
        };
        (r == vk::Result::SUCCESS).then_some((stamps[0], stamps[1]))
    }
}

/// `vkGetCalibratedTimestampsKHR` (or `EXT`'s), and the CPU's clock it reads beside the card's.
pub(crate) struct Clock {
    get: vk::PFN_vkGetCalibratedTimestampsKHR,
    host: vk::TimeDomainKHR,
}

impl Clock {
    /// The CPU clock D3D12 calibrates against.
    const HOST: vk::TimeDomainKHR = if cfg!(windows) {
        vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER
    } else {
        vk::TimeDomainKHR::CLOCK_MONOTONIC
    };

    /// Where `extension` (`VK_KHR_calibrated_timestamps` or `EXT`'s) is enabled on `device` and
    /// calibrates the card's clock with [`Clock::HOST`].
    pub(crate) fn load(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &ash::Device,
        extension: &std::ffi::CStr,
    ) -> Option<Self> {
        let khr = extension == ash::khr::calibrated_timestamps::NAME;
        let (domains, get) = if khr {
            (
                c"vkGetPhysicalDeviceCalibrateableTimeDomainsKHR",
                c"vkGetCalibratedTimestampsKHR",
            )
        } else {
            (
                c"vkGetPhysicalDeviceCalibrateableTimeDomainsEXT",
                c"vkGetCalibratedTimestampsEXT",
            )
        };
        // SAFETY: the functions by their names, of the types the extensions give them.
        unsafe {
            let domains: vk::PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR =
                std::mem::transmute(
                    entry.get_instance_proc_addr(instance.handle(), domains.as_ptr())?,
                );
            let get: vk::PFN_vkGetCalibratedTimestampsKHR =
                std::mem::transmute(instance.get_device_proc_addr(device.handle(), get.as_ptr())?);
            let mut count = 0;
            if domains(physical, &mut count, std::ptr::null_mut()) != vk::Result::SUCCESS {
                return None;
            }
            let mut list = vec![vk::TimeDomainKHR::DEVICE; count as usize];
            let r = domains(physical, &mut count, list.as_mut_ptr());
            if !matches!(r, vk::Result::SUCCESS | vk::Result::INCOMPLETE) {
                return None;
            }
            list.truncate(count as usize);
            (list.contains(&vk::TimeDomainKHR::DEVICE) && list.contains(&Self::HOST)).then_some(
                Self {
                    get,
                    host: Self::HOST,
                },
            )
        }
    }
}

impl List {
    /// `BeginQuery` (occlusion; timestamps have none).
    pub fn begin_query(&mut self, heap: &QueryHeap, index: u32) {
        self.flush_barriers();
        if heap.kind == QueryKind::Timestamp {
            return;
        }
        self.end_pass();
        let flags = if heap.kind == QueryKind::Occlusion {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        unsafe {
            self.device
                .raw
                .cmd_begin_query(self.raw, heap.raw, index, flags)
        };
    }

    /// `EndQuery`: an occlusion query's end, or a timestamp once the work before it is done.
    pub fn end_query(&mut self, heap: &QueryHeap, index: u32) {
        self.flush_barriers();
        if heap.kind == QueryKind::Timestamp {
            unsafe {
                self.device.raw.cmd_write_timestamp2(
                    self.raw,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    heap.raw,
                    index,
                )
            };
            return;
        }
        self.end_pass();
        unsafe { self.device.raw.cmd_end_query(self.raw, heap.raw, index) };
    }

    /// `ResolveQueryData`: queries `first..first + count` as 64-bit values at `offset` of `to`
    /// (in [`State::CopyDest`](crate::State)), then reset for their next use.
    pub fn resolve_queries(
        &mut self,
        heap: &QueryHeap,
        first: u32,
        count: u32,
        to: &Buffer,
        offset: u64,
    ) {
        // (the heap's queries and the buffer's room alone: past either, left out)
        let room = to.size.saturating_sub(offset) / 8;
        let count = count
            .min(heap.count.saturating_sub(first))
            .min(u32::try_from(room).unwrap_or(u32::MAX));
        if count == 0 || !offset.is_multiple_of(8) {
            crate::list::said_once(
                &crate::list::CUT[3],
                "query results: a resolve past its heap or its buffer left out",
            );
            return;
        }
        self.flush_barriers();
        self.crumb("ResolveQueryData");
        self.end_pass();
        let bytes = 8 * u64::from(count);
        self.transfer_write(crate::list::Written::buffer(to, offset, bytes));
        let d = &self.device.raw;
        unsafe {
            d.cmd_copy_query_pool_results(
                self.raw,
                heap.raw,
                first,
                count,
                to.raw,
                offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
            d.cmd_reset_query_pool(self.raw, heap.raw, first, count);
        }
    }
}
