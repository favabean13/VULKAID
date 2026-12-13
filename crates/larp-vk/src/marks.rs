//! Immediate writes (`WriteBufferImmediate`) and debug markers (`SetMarker`, `BeginEvent`,
//! `EndEvent`: PIX's on D3D12, `VK_EXT_debug_utils` labels here).

use std::ffi::CString;

use ash::vk;

use crate::error::{Error, Result};
use crate::list::List;
use crate::memory::Buffer;

fn label(text: &str) -> CString {
    CString::new(text.replace('\0', " ")).unwrap_or_default()
}

impl List {
    /// `WriteBufferImmediate`: each 32-bit value at its byte offset (a multiple of 4) of its
    /// buffer, in command order, as a copy writes (the buffers in
    /// [`State::CopyDest`](crate::State)).
    pub fn write_immediate(&mut self, writes: &[(&Buffer, u64, u32)]) -> Result<()> {
        self.flush_barriers();
        self.crumb("WriteBufferImmediate");
        self.end_pass();
        for &(buffer, offset, value) in writes {
            if !offset.is_multiple_of(4) || offset + 4 > buffer.size {
                return Err(Error::Other(format!(
                    "an immediate write at {offset} of a buffer of {} bytes",
                    buffer.size
                )));
            }
            self.transfer_write(crate::list::Written::buffer(buffer, offset, 4));
            unsafe {
                self.device.raw.cmd_update_buffer(
                    self.raw,
                    buffer.raw,
                    offset,
                    &value.to_le_bytes(),
                )
            };
        }
        Ok(())
    }

    /// `SetMarker`: a label at this point of the list.
    pub fn marker(&mut self, text: &str) {
        let Some(labels) = &self.device.labels else {
            return;
        };
        let name = label(text);
        let info = vk::DebugUtilsLabelEXT::default().label_name(&name);
        unsafe { labels.cmd_insert_debug_utils_label(self.raw, &info) };
    }

    /// `BeginEvent`: a labelled region, closed by [`List::end_event`]. Regions may span a
    /// rendering pass's end and begin; the list keeps them in order.
    pub fn begin_event(&mut self, text: &str) {
        let device = self.device.clone();
        let Some(labels) = &device.labels else {
            return;
        };
        // (a pass open here may close inside the region: closed now, it is the region's)
        self.end_pass();
        let name = label(text);
        let info = vk::DebugUtilsLabelEXT::default().label_name(&name);
        unsafe { labels.cmd_begin_debug_utils_label(self.raw, &info) };
        self.events += 1;
    }

    /// `EndEvent`; nothing where no region is open.
    pub fn end_event(&mut self) {
        let device = self.device.clone();
        let Some(labels) = &device.labels else {
            return;
        };
        if self.events == 0 {
            return;
        }
        self.end_pass();
        unsafe { labels.cmd_end_debug_utils_label(self.raw) };
        self.events -= 1;
    }

    /// Closes the regions left open, at the list's end (D3D12 does not mind them; Vulkan does).
    pub(crate) fn close_events(&mut self) {
        while self.events > 0 {
            self.end_event();
        }
    }
}
