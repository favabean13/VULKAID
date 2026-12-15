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
//!
//! Where the device has `VK_NV_device_diagnostic_checkpoints` (NVIDIA) and no AMD marker, the
//! marks are the driver's checkpoints instead: one a command, inside rendering passes too, and
//! nothing waits for them, so the work runs as it does without breadcrumbs. After a loss each
//! queue tells the last checkpoint its work began past and the last it finished past
//! ([`Device::lost_checkpoints`]).

use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};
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
    /// The pipelines bound last, graphics and compute (raw handles, 0: none): what the next
    /// draw or dispatch runs, named in the breadcrumbs ([`Device::name_pipeline`]).
    pub(crate) bound: [u64; 2],
}

pub(crate) struct Shared {
    /// The list's number in its checkpoints (from 1).
    id: u32,
    buffer: Buffer,
    /// Each command, and the pipeline it ran (0: none).
    ops: Mutex<Vec<(&'static str, u64)>>,
}

impl Shared {
    fn ops(&self) -> std::sync::MutexGuard<'_, Vec<(&'static str, u64)>> {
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

    /// The commands as their names, each with its pipeline's where `device` has one.
    fn named_ops(&self, device: &Device) -> Vec<String> {
        let names = device
            .pipeline_names
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ops()
            .iter()
            .map(|&(op, pipeline)| match names.get(&pipeline) {
                Some(name) if pipeline != 0 => format!("{op} {name}"),
                _ => op.to_owned(),
            })
            .collect()
    }

    fn breadcrumbs(&self, device: &Device) -> Breadcrumbs {
        let (begun, ended) = self.marks();
        let ops = self.named_ops(device);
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
                id: {
                    static NEXT: AtomicU32 = AtomicU32::new(1);
                    NEXT.fetch_add(1, Ordering::Relaxed)
                },
                buffer,
                ops: Mutex::new(Vec::new()),
            }),
            bound: [0; 2],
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
        self.bound = [0; 2];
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
    /// The list's commands, numbered from 1: each its D3D12 name, and the pipeline it ran
    /// where it ran one that was named ([`Device::name_pipeline`]).
    pub ops: Vec<String>,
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
    pub fn in_flight(&self) -> Vec<(u32, &str)> {
        (self.ended + 1..=self.begun.max(self.ended))
            .filter_map(|n| self.ops.get(n as usize - 1).map(|op| (n, op.as_str())))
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
        // (the pipeline it runs: a draw's the graphics one, a dispatch's the compute one)
        let pipeline = match what {
            "Dispatch" => c.bound[1],
            "DrawInstanced" | "DrawIndexedInstanced" | "DispatchMesh" => c.bound[0],
            "ExecuteIndirect" => c.bound.into_iter().max().unwrap_or(0),
            _ => 0,
        };
        let n = {
            let mut ops = c.shared.ops();
            ops.push((what, pipeline));
            ops.len() as u32
        };
        let buffer = c.shared.buffer.raw;
        if let Some(points) = &self.device.checkpoints {
            // SAFETY: a recording list; the marker is a number, never read through.
            unsafe { points.cmd_set_checkpoint(self.raw, checkpoint(c.shared.id, n)) };
            return;
        }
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
        if let Some(points) = &self.device.checkpoints {
            // SAFETY: as in `crumb`.
            unsafe { points.cmd_set_checkpoint(self.raw, checkpoint(c.shared.id, n + 1)) };
            return;
        }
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
        Some(self.crumbs.as_ref()?.shared.breadcrumbs(&self.device))
    }
}

/// A checkpoint's marker: the list's number and the command's (the one after the last: the
/// list's end).
fn checkpoint(list: u32, command: u32) -> *const std::ffi::c_void {
    ((u64::from(list) << 32) | u64::from(command)) as usize as *const std::ffi::c_void
}

/// A marker's list and command.
fn of_checkpoint(marker: *mut std::ffi::c_void) -> (u32, u32) {
    let v = marker as usize as u64;
    ((v >> 32) as u32, v as u32)
}

impl Device {
    /// With breadcrumbs as NVIDIA's checkpoints ([`Caps::checkpoints`](crate::Caps)), after a
    /// loss of the device: for each queue, the last command whose start its work passed and
    /// the last before which all of it had finished, with the commands between (what the loss
    /// caught running). Empty without checkpoints.
    pub fn lost_checkpoints(&self) -> Vec<String> {
        let Some(points) = &self.checkpoints else {
            return Vec::new();
        };
        let lists: Vec<Arc<Shared>> = self
            .crumb_lists
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(|l| l.upgrade())
            .collect();
        let name = |list: u32, command: u32| {
            let ops = lists
                .iter()
                .find(|l| l.id == list)
                .map(|l| l.named_ops(self));
            match ops {
                None => format!("list {list} (gone) command {command}"),
                Some(ops) => match ops.get(command as usize - 1) {
                    _ if command == 0 => format!("list {list} before its first command"),
                    Some(op) => format!("list {list} command {command} {op} (of {})", ops.len()),
                    None => format!("list {list} past its last command ({})", ops.len()),
                },
            }
        };
        let mut seen = Vec::new();
        let mut out = Vec::new();
        for q in self
            .queues
            .iter()
            .chain(self.spare.0.iter())
            .chain(self.spare.1.iter())
        {
            if seen.contains(&q.raw) {
                continue;
            }
            seen.push(q.raw);
            // SAFETY: a queue of the device; the driver writes as many entries as it counted.
            let data = unsafe {
                let n = points.get_queue_checkpoint_data_len(q.raw);
                let mut data = vec![vk::CheckpointDataNV::default(); n];
                points.get_queue_checkpoint_data(q.raw, &mut data);
                data
            };
            if data.is_empty() {
                continue;
            }
            let at = |stage: vk::PipelineStageFlags| {
                data.iter()
                    .find(|d| d.stage.contains(stage))
                    .map(|d| of_checkpoint(d.p_checkpoint_marker))
            };
            let (top, bottom) = (
                at(vk::PipelineStageFlags::TOP_OF_PIPE),
                at(vk::PipelineStageFlags::BOTTOM_OF_PIPE),
            );
            let mut line = format!("queue {}.{}:", q.family, q.index);
            match top {
                Some((l, c)) => line.push_str(&format!(" begun up to {}", name(l, c))),
                None => line.push_str(" nothing begun past a checkpoint"),
            }
            match bottom {
                Some((l, c)) if c > 0 => {
                    line.push_str(&format!("; finished before {}", name(l, c)))
                }
                Some((l, _)) => line.push_str(&format!("; nothing of list {l} finished")),
                None => line.push_str("; nothing finished past a checkpoint"),
            }
            if let (Some((tl, tc)), Some((bl, bc))) = (top, bottom)
                && tl == bl
                && tc > bc
            {
                let ops = lists.iter().find(|l| l.id == tl).map(|l| l.named_ops(self));
                if let Some(ops) = ops {
                    let running: Vec<String> = (bc.max(1)..=tc)
                        .filter_map(|n| ops.get(n as usize - 1).map(|op| format!("{n} {op}")))
                        .collect();
                    line.push_str(&format!("; running: {}", running.join(", ")));
                }
            }
            for d in &data {
                let (l, c) = of_checkpoint(d.p_checkpoint_marker);
                line.push_str(&format!(" [{:?}: {l}/{c}]", d.stage));
            }
            out.push(line);
        }
        out
    }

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
            .map(|l| l.breadcrumbs(self))
            .filter(|b| b.begun != 0 && !b.complete())
            .collect()
    }

    /// What the driver tells of the device's loss (`VK_EXT_device_fault`): its description, the
    /// addresses of the fault with what was done there, and vendor codes. `None` where the
    /// device has no `VK_EXT_device_fault`; where the driver gives no report, why.
    pub fn fault_report(&self) -> Option<String> {
        let (mut text, addresses, vendors) = match self.fault_info()? {
            Ok(f) => f,
            Err(e) => return Some(e),
        };
        for a in &addresses {
            let (low, high) = range(a);
            text.push_str(&format!("; {:?} at {low:#x}..{high:#x}", a.address_type));
            // (with breadcrumbs: which object held it, `crate::addresses`; the program's own
            // address says nothing)
            if a.address_type != vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_UNKNOWN
                && a.address_type != vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_INVALID
                && a.address_type != vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_FAULT
            {
                text.push_str(&crate::addresses::owner(low));
                text.push_str(&crate::descriptor::slots_near(low));
            }
        }
        for v in &vendors {
            let what = v
                .description_as_c_str()
                .map(|d| d.to_string_lossy().into_owned())
                .unwrap_or_default();
            text.push_str(&format!(
                "; vendor: {what} (code {:#x}, data {:#x})",
                v.vendor_fault_code, v.vendor_fault_data
            ));
        }
        if text.is_empty() {
            text = "the driver's report is empty (no description, address or vendor code)".into();
        }
        Some(text)
    }

    /// The ranges the device's loss faulted in (`VK_EXT_device_fault`), each as far as the
    /// driver knows it: none without a report.
    pub fn fault_ranges(&self) -> Vec<(u64, u64)> {
        match self.fault_info() {
            Some(Ok((_, addresses, _))) => addresses.iter().map(range).collect(),
            _ => Vec::new(),
        }
    }

    /// The driver's report of the loss: its description, addresses and vendor codes.
    fn fault_info(&self) -> Option<std::result::Result<Fault, String>> {
        let fault = self.fault.as_ref()?;
        let get = fault.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        if let Err(e) =
            unsafe { get(self.raw.handle(), &mut counts, std::ptr::null_mut()) }.result()
        {
            return Some(Err(format!("no report: vkGetDeviceFaultInfoEXT: {e:?}")));
        }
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
        // (INCOMPLETE: the vendor's binary dump, not asked for, is left out; the rest is there)
        match unsafe { get(self.raw.handle(), &mut counts, &mut info) } {
            vk::Result::SUCCESS | vk::Result::INCOMPLETE => {}
            e => return Some(Err(format!("no report: vkGetDeviceFaultInfoEXT: {e:?}"))),
        }
        let text = info
            .description_as_c_str()
            .map(|d| d.to_string_lossy().into_owned())
            .unwrap_or_default();
        addresses.truncate(counts.address_info_count as usize);
        vendors.truncate(counts.vendor_info_count as usize);
        Some(Ok((text, addresses, vendors)))
    }
}

/// The driver's report of a loss: its description, addresses and vendor codes.
type Fault = (
    String,
    Vec<vk::DeviceFaultAddressInfoEXT>,
    Vec<vk::DeviceFaultVendorInfoEXT>,
);

/// A fault address as the range it is known within (its precision).
fn range(a: &vk::DeviceFaultAddressInfoEXT) -> (u64, u64) {
    let step = a.address_precision.max(1);
    let low = a.reported_address & !(step - 1);
    (low, low + step)
}

#[cfg(test)]
mod tests {
    use super::Breadcrumbs;

    #[test]
    fn a_checkpoint_names_its_list_and_command() {
        for (list, command) in [(1, 0), (7, 1), (u32::MAX, u32::MAX), (123_456, 98_765)] {
            let marker = super::checkpoint(list, command).cast_mut();
            assert_eq!(super::of_checkpoint(marker), (list, command));
        }
    }

    #[test]
    fn reports_say_what_was_in_flight() {
        let ops: Vec<String> = ["Draw", "Dispatch", "CopyBufferRegion", "Draw"]
            .map(String::from)
            .into();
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
