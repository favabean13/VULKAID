//! The menu on a Vulkan device: the drawing built by the C++ (fonts, menu, panels), handed to
//! `larp_vk::Ui` (`cpp/draw_data.cpp`); and previews, drawn on a device of their own.

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::Arc;
use std::time::Duration;

use larp_vk::{
    Barrier, Buffer, Device, DeviceOptions, Fence, Footprint, HeapKind, Image, ImageDesc,
    ImageView, List, QueueKind, State, UiCommand, UiFormat, UiFrame, UiList, UiVertex, ViewUse, vk,
};

use crate::{Keys, MenuView, PanelView, Ui, ffi};

/// `LarpDrawCommand`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DrawCommand {
    clip: [f32; 4],
    texture: u64,
    vertex_offset: u32,
    index_offset: u32,
    count: u32,
}

/// `LarpDrawList` (its vertices are `LarpDrawVertex`, laid out as [`UiVertex`]).
#[repr(C)]
#[derive(Clone, Copy)]
struct DrawList {
    vertices: *const UiVertex,
    vertex_count: i32,
    indices: *const u16,
    index_count: i32,
    first_command: i32,
    command_count: i32,
}

impl Default for DrawList {
    fn default() -> Self {
        Self {
            vertices: null(),
            vertex_count: 0,
            indices: null(),
            index_count: 0,
            first_command: 0,
            command_count: 0,
        }
    }
}

/// `LarpDrawFrame`.
#[repr(C)]
#[derive(Default)]
struct DrawFrame {
    pos: [f32; 2],
    size: [f32; 2],
    scale: [f32; 2],
    list_count: i32,
    command_count: i32,
}

/// `LarpTextureRequest`.
#[repr(C)]
#[derive(Clone, Copy)]
struct TextureRequest {
    handle: *mut c_void,
    want: i32,
    alpha8: i32,
    width: i32,
    height: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    pixels: *const u8,
    pitch: i32,
    id: u64,
}

impl Default for TextureRequest {
    fn default() -> Self {
        Self {
            handle: null_mut(),
            want: 0,
            alpha8: 0,
            width: 0,
            height: 0,
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            pixels: null(),
            pitch: 0,
            id: 0,
        }
    }
}

const CREATE: i32 = 1;
const UPDATE: i32 = 2;
const DESTROY: i32 = 3;

unsafe extern "C" {
    fn larp_ui_activate(ui: *mut ffi::LarpUi) -> i32;
    fn larp_ui_textures(out: *mut TextureRequest, cap: i32) -> i32;
    fn larp_ui_texture_done(handle: *mut c_void, id: u64);
    fn larp_ui_draw_frame(frame: *mut DrawFrame) -> i32;
    fn larp_ui_draw_lists(lists: *mut DrawList, commands: *mut DrawCommand);
}

/// `len` items at `p`, or none.
///
/// # Safety
/// `p` points at `len` items (or is null) that outlive the slice.
unsafe fn slice<'a, T>(p: *const T, len: i32) -> &'a [T] {
    if p.is_null() || len <= 0 {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(p, len as usize) }
}

impl Ui {
    /// Draws the frame built last into `list` over `target` (in the render-target state) with
    /// `renderer` (made on the list's device with as many frames in flight as the drawing):
    /// ImGui's texture requests first, then its draw lists. Starts the renderer's next frame,
    /// whose last use must have finished. False if there was nothing to draw.
    pub fn record(
        &mut self,
        renderer: &mut larp_vk::Ui,
        list: &mut List,
        target: &ImageView,
    ) -> larp_vk::Result<bool> {
        // SAFETY: the drawing is live, its context made current for the calls that follow,
        // which read its last frame (kept by ImGui until the next).
        unsafe {
            if larp_ui_activate(self.0.as_ptr()) == 0 {
                return Ok(false);
            }
            renderer.begin_frame();
            let n = larp_ui_textures(null_mut(), 0).max(0);
            let mut requests = vec![TextureRequest::default(); n as usize];
            let n = larp_ui_textures(requests.as_mut_ptr(), n).clamp(0, n) as usize;
            for r in &requests[..n] {
                let format = if r.alpha8 != 0 {
                    UiFormat::Alpha8
                } else {
                    UiFormat::Rgba8
                };
                let bpp = if r.alpha8 != 0 { 1 } else { 4 };
                let bytes = if r.h > 0 {
                    r.pitch.max(0) as usize * (r.h as usize - 1) + (r.w.max(0) * bpp) as usize
                } else {
                    0
                };
                let pixels = slice(r.pixels, bytes as i32);
                match r.want {
                    CREATE => {
                        let id = renderer.create_texture(
                            list,
                            r.width as u32,
                            r.height as u32,
                            format,
                            pixels,
                        )?;
                        larp_ui_texture_done(r.handle, id);
                    }
                    UPDATE => {
                        let rect = (r.x as u32, r.y as u32, r.w as u32, r.h as u32);
                        renderer.update_texture(list, r.id, rect, r.pitch as u32, pixels)?;
                        larp_ui_texture_done(r.handle, r.id);
                    }
                    DESTROY => {
                        renderer.destroy_texture(r.id);
                        larp_ui_texture_done(r.handle, 0);
                    }
                    _ => {}
                }
            }

            let mut frame = DrawFrame::default();
            if larp_ui_draw_frame(&mut frame) == 0 {
                return Ok(false);
            }
            let mut lists = vec![DrawList::default(); frame.list_count.max(0) as usize];
            let mut commands = vec![DrawCommand::default(); frame.command_count.max(0) as usize];
            larp_ui_draw_lists(lists.as_mut_ptr(), commands.as_mut_ptr());
            let commands: Vec<UiCommand> = commands
                .iter()
                .map(|c| UiCommand {
                    clip: c.clip,
                    texture: c.texture,
                    vertex_offset: c.vertex_offset,
                    index_offset: c.index_offset,
                    count: c.count,
                })
                .collect();
            let lists: Vec<UiList<'_>> = lists
                .iter()
                .map(|l| {
                    let first = l.first_command.max(0) as usize;
                    let n = l.command_count.max(0) as usize;
                    UiList {
                        vertices: slice(l.vertices, l.vertex_count),
                        indices: slice(l.indices, l.index_count),
                        commands: commands.get(first..first + n).unwrap_or(&[]),
                    }
                })
                .collect();
            renderer.draw(
                list,
                target,
                &UiFrame {
                    display_pos: frame.pos,
                    display_size: frame.size,
                    scale: frame.scale,
                    lists: &lists,
                },
            )?;
        }
        Ok(true)
    }
}

/// Pictures of the menu (and `panel` at every step) on a device of its own (RGBA, `width` x
/// `height` each): `steps` the menus (`None`: closed) at their times in seconds, the steps marked
/// kept read back, in order. Over `background` (RGBA), else a plain gradient. None where the
/// system has no Vulkan device.
pub fn preview(
    steps: &[(Option<&MenuView>, f64, bool)],
    panel: Option<&PanelView>,
    width: u32,
    height: u32,
    background: Option<&[u8]>,
) -> Vec<Vec<u8>> {
    preview_keyed(steps, None, panel, width, height, background)
}

/// [`preview`] with `keys` in place of the game's.
pub fn preview_keyed(
    steps: &[(Option<&MenuView>, f64, bool)],
    keys: Option<&Keys>,
    panel: Option<&PanelView>,
    width: u32,
    height: u32,
    background: Option<&[u8]>,
) -> Vec<Vec<u8>> {
    let device = match Device::new(&DeviceOptions::headless()) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("larp-imgui preview: no Vulkan device ({e})");
            return Vec::new();
        }
    };
    draw_preview(&device, steps, keys, panel, (width, height), background).unwrap_or_else(|e| {
        eprintln!("larp-imgui preview: {e}");
        Vec::new()
    })
}

fn unmapped() -> larp_vk::Error {
    larp_vk::Error::Other("a host-visible buffer is not mapped".to_owned())
}

fn draw_preview(
    device: &Arc<Device>,
    steps: &[(Option<&MenuView>, f64, bool)],
    keys: Option<&Keys>,
    panel: Option<&PanelView>,
    (width, height): (u32, u32),
    background: Option<&[u8]>,
) -> larp_vk::Result<Vec<Vec<u8>>> {
    let Some(mut ui) = Ui::new() else {
        return Ok(Vec::new());
    };
    let mut renderer = larp_vk::Ui::new(device, 2)?;
    let target = Image::committed(
        device,
        ImageDesc {
            dim: vk::ImageType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            width,
            height,
            depth_or_layers: 1,
            mips: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: true,
            depth_stencil: false,
            unordered_access: false,
            shader_resource: false,
        },
    )?;
    let view = ImageView::whole(&target, 0, ViewUse::Target)?;
    let size = width as usize * height as usize * 4;
    let upload = Buffer::committed(device, HeapKind::Upload, size as u64)?;
    let readback = Buffer::committed(device, HeapKind::Readback, size as u64)?;
    {
        // SAFETY: a new buffer no queue has yet.
        let bytes = unsafe { upload.mapped() }.ok_or_else(unmapped)?;
        match background.filter(|b| b.len() == size) {
            Some(b) => bytes[..size].copy_from_slice(b),
            None => {
                for (i, px) in bytes[..size].chunks_exact_mut(4).enumerate() {
                    let (x, y) = ((i as u32 % width) as u64, (i as u32 / width) as u64);
                    let (w, h) = (u64::from(width), u64::from(height));
                    px.copy_from_slice(&[
                        (40 + 60 * x / w) as u8,
                        60,
                        (70 + 50 * y / h) as u8,
                        255,
                    ]);
                }
            }
        }
    }
    let footprint = Footprint {
        offset: 0,
        row_pitch: width * 4,
        width,
        height,
        depth: 1,
        slice_height: 0,
    };
    let whole = (0, 0, vk::ImageAspectFlags::COLOR);
    let mut list = List::new(device, QueueKind::Graphics)?;
    let done = Fence::new(device, 0)?;
    let mut pictures = Vec::new();
    let image = |before, after| Barrier::Image {
        image: &target,
        before,
        after,
        mips: None,
        layers: None,
    };
    for &(menu, time, keep) in steps {
        ui.frame_keyed(menu, keys, panel, width, height, 0.0, time);
        if !keep {
            continue;
        }
        list.begin()?;
        list.barrier(&[image(State::Undefined, State::CopyDest)]);
        list.copy_buffer_to_image(&target, whole, vk::Offset3D::default(), &upload, footprint)?;
        list.barrier(&[image(State::CopyDest, State::RenderTarget)]);
        ui.record(&mut renderer, &mut list, &view)?;
        list.barrier(&[image(State::RenderTarget, State::CopySource)]);
        list.copy_image_to_buffer(
            &readback,
            footprint,
            &target,
            whole,
            vk::Offset3D::default(),
        )?;
        list.end()?;
        let value = pictures.len() as u64 + 1;
        device
            .queue(QueueKind::Graphics)
            .submit(device, &[list.raw], &[], &[(&done, value)])?;
        done.wait(value, Some(Duration::from_secs(30)))?;
        // SAFETY: the copy has finished and nothing else maps the buffer.
        pictures.push(unsafe { readback.mapped() }.ok_or_else(unmapped)?[..size].to_vec());
    }
    Ok(pictures)
}
