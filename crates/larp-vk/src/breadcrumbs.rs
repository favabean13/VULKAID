//! Crash breadcrumbs and fault reports: what D3D12's device-removed data gives after a loss of
//! the device (its automatic breadcrumbs and page-fault address), on Vulkan.
//!
//! With breadcrumbs on ([`DeviceOptions::breadcrumbs`](crate::DeviceOptions)), each list numbers
//! the commands it records and marks, in memory the CPU reads, the last command begun and the
//! last ended. Where the device has `VK_AMD_buffer_marker` the pipeline writes the marks as it
//! reaches each command, inside rendering passes too; elsewhere they are buffer writes, which
//! close the open pass and wait for what is before them (as vkd3d-proton's synchronous
//! breadcrumbs do). After a loss, each list that was in flight tells which of its commands had
//! begun and not ended ([`List::breadcrumbs`]), and the device tells what its driver knows of
//! the fault, such as the address (`VK_EXT_device_fault`, [`Device::fault_report`]).

use std::fmt;
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::device::Device;
use crate::list::List;
use crate::memory::{Buffer, HeapKind};

/// A list's marks: the last command begun at byte 0 of `buffer`, the last ended at byte 4 (each
/// numbered from 1), and what each command was. The device keeps every list's
/// ([`Device::lost_lists`]).
pub(crate) struct Crumbs {
    shared: Arc<Shared>,
}

pub(crate) struct Shared {
    buffer: Buffer,
    ops: Mutex<Vec<&'static str>>,
}

impl Shared {
    fn ops(&self) -> std::sync::MutexGuard<'_, Vec<&'static str>> {
        self.ops.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn marks(&self) -> (u32, u32) {
        // SAFETY: plain reads of memory the card may still write (read as it is).
        let Some(m) = (unsafe { self.buffer.mapped() }) else {
            return (0, 0);
        };
        let word = |at: usize| unsafe { std::ptr::read_volatile(m.as_ptr().add(at).cast::<u32>()) };
        (word(0), word(4))
    }

    fn breadcrumbs(&self) -> Breadcrumbs {
        let (begun, ended) = self.marks();
        let ops = self.ops().clone();
        let n = ops.len() as u32;
        Breadcrumbs {
            ops,
            begun: begun.min(n),
            ended: ended.min(n),
        }
    }
}

impl Crumbs {
    pub fn new(device: &Arc<Device>) -> crate::Result<Self> {
        let buffer = Buffer::committed(device, HeapKind::Upload, 256)?;
        let crumbs = Self {
            shared: Arc::new(Shared {
                buffer,
                ops: Mutex::new(Vec::new()),
            }),
        };
        crumbs.clear();
        let mut lists = device.crumb_lists.lock().unwrap_or_else(|e| e.into_inner());
        lists.retain(|l| l.strong_count() != 0);
        lists.push(Arc::downgrade(&crumbs.shared));
        Ok(crumbs)
    }

    /// Recording begins again (the list's last submission has finished).
    pub fn reset(&mut self) {
        self.shared.ops().clear();
        self.clear();
    }

    fn clear(&self) {
        // SAFETY: no submission of the list runs, and nothing else maps the buffer.
        if let Some(m) = unsafe { self.shared.buffer.mapped() } {
            m[..8].fill(0);
        }
    }
}

/// How far a list's commands had run: from [`List::breadcrumbs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Breadcrumbs {
    /// The list's commands, numbered from 1.
    pub ops: Vec<&'static str>,
    /// The last command begun and the last ended (0: none).
    pub begun: u32,
    pub ended: u32,
}

impl Breadcrumbs {
    /// Every command ended.
    pub fn complete(&self) -> bool {
        self.ended as usize >= self.ops.len()
    }

    /// The commands begun and not ended, by number.
    pub fn in_flight(&self) -> Vec<(u32, &'static str)> {
        (self.ended + 1..=self.begun.max(self.ended))
            .filter_map(|n| self.ops.get(n as usize - 1).map(|&op| (n, op)))
            .collect()
    }
}

impl fmt::Display for Breadcrumbs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.ops.len();
        if self.complete() {
            return write!(f, "all {n} commands ended");
        }
        if self.begun == 0 {
            return write!(f, "none of {n} commands begun");
        }
        write!(f, "{} of {n} commands ended", self.ended)?;
        let flying = self.in_flight();
        if !flying.is_empty() {
            write!(f, "; begun and not ended:")?;
            for (i, (at, op)) in flying.iter().enumerate() {
                write!(f, "{} {at} {op}", if i == 0 { "" } else { "," })?;
            }
        }
        if let Some(next) = self.ops.get(self.begun as usize) {
            write!(f, "; next: {} {next}", self.begun + 1)?;
        }
        Ok(())
    }
}

impl List {
    /// Marks the start of command `what` (and the end of the one before).
    pub(crate) fn crumb(&mut self, what: &'static str) {
        let Some(c) = &mut self.crumbs else { return };
        let n = {
            let mut ops = c.shared.ops();
            ops.push(what);
            ops.len() as u32
        };
        let buffer = c.shared.buffer.raw;
        if let Some(marker) = &self.device.marker {
            let write = marker.fp().cmd_write_buffer_marker2_amd;
            unsafe {
                write(
                    self.raw,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    buffer,
                    4,
                    n - 1,
                );
                write(self.raw, vk::PipelineStageFlags2::TOP_OF_PIPE, buffer, 0, n);
            }
            return;
        }
        self.end_pass();
        self.crumb_writes(buffer, n);
    }

    /// The end of the last command, as the list closes.
    pub(crate) fn last_crumb(&mut self) {
        let Some(c) = &self.crumbs else { return };
        let (buffer, n) = (c.shared.buffer.raw, c.shared.ops().len() as u32);
        if let Some(marker) = &self.device.marker {
            let write = marker.fp().cmd_write_buffer_marker2_amd;
            unsafe {
                write(
                    self.raw,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    buffer,
                    4,
                    n,
                )
            };
            return;
        }
        self.crumb_writes(buffer, n + 1);
    }

    /// Without the AMD marker: once everything before has run, command `n - 1` ended and `n`
    /// begun.
    fn crumb_writes(&mut self, buffer: vk::Buffer, n: u32) {
        let d = &self.device.raw;
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        unsafe {
            d.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().memory_barriers(&before),
            );
            d.cmd_fill_buffer(self.raw, buffer, 4, 4, n - 1);
            d.cmd_fill_buffer(self.raw, buffer, 0, 4, n);
        }
    }

    /// How far the list's last submission ran (with breadcrumbs on): read after a loss of the
    /// device, for each list that was in flight.
    pub fn breadcrumbs(&self) -> Option<Breadcrumbs> {
        Some(self.crumbs.as_ref()?.shared.breadcrumbs())
    }
}

impl Device {
    /// With breadcrumbs on, after a loss of the device: the breadcrumbs of every list whose
    /// commands had begun and not all ended (those the loss caught running).
    pub fn lost_lists(&self) -> Vec<Breadcrumbs> {
        let lists: Vec<_> = self
            .crumb_lists
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        lists
            .iter()
            .map(|l| l.breadcrumbs())
            .filter(|b| b.begun != 0 && !b.complete())
            .collect()
    }

    /// What the driver tells of the device's loss (`VK_EXT_device_fault`): its description, the
    /// addresses of the fault with what was done there, and vendor codes. `None` where the
    /// device has no such report or gives none.
    pub fn fault_report(&self) -> Option<String> {
        let fault = self.fault.as_ref()?;
        let get = fault.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        unsafe { get(self.raw.handle(), &mut counts, std::ptr::null_mut()) }
            .result()
            .ok()?;
        let mut addresses =
            vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendors =
            vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        counts.vendor_binary_size = 0;
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: addresses.as_mut_ptr(),
            p_vendor_infos: vendors.as_mut_ptr(),
            ..Default::default()
        };
        unsafe { get(self.raw.handle(), &mut counts, &mut info) }
            .result()
            .ok()?;
        let mut text = info
            .description_as_c_str()
            .map(|d| d.to_string_lossy().into_owned())
            .unwrap_or_default();
        for a in addresses.iter().take(counts.address_info_count as usize) {
            // (the address is known to within its precision: the range it rounds to)
            let low = a.reported_address & !(a.address_precision.max(1) - 1);
            text.push_str(&format!(
                "; {:?} at {low:#x}..{:#x}",
                a.address_type,
                low + a.address_precision.max(1)
            ));
        }
        for v in vendors.iter().take(counts.vendor_info_count as usize) {
            let what = v
                .description_as_c_str()
                .map(|d| d.to_string_lossy().into_owned())
                .unwrap_or_default();
            text.push_str(&format!(
                "; vendor: {what} (code {:#x}, data {:#x})",
                v.vendor_fault_code, v.vendor_fault_data
            ));
        }
        Some(text)
    }
}

#[cfg(test)]
mod tests {
    use super::Breadcrumbs;

    #[test]
    fn reports_say_what_was_in_flight() {
        let ops = vec!["Draw", "Dispatch", "CopyBufferRegion", "Draw"];
        let b = |begun, ended| Breadcrumbs {
            ops: ops.clone(),
            begun,
            ended,
        };
        assert_eq!(b(4, 4).to_string(), "all 4 commands ended");
        assert_eq!(b(0, 0).to_string(), "none of 4 commands begun");
        assert_eq!(
            b(3, 1).to_string(),
            "1 of 4 commands ended; begun and not ended: 2 Dispatch, 3 CopyBufferRegion; \
             next: 4 Draw"
        );
        assert_eq!(
            b(3, 1).in_flight(),
            [(2, "Dispatch"), (3, "CopyBufferRegion")]
        );
    }
}
