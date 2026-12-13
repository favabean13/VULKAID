//! Copies between textures (`CopyTextureRegion` of two textures, `CopyResource`), read back:
//! a region to an offset, every subresource of a texture, depth to color and back (through a
//! buffer on Vulkan), and a block-compressed texture to an uncompressed one of its block's size.

mod common;

use std::sync::Arc;
use std::time::Duration;

use larp_vk::{
    Barrier, Box3, Buffer, Device, Fence, Footprint, HeapKind, Image, ImageDesc, ImageView, List,
    QueueKind, State, ViewUse, format, vk,
};

const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;

fn texture(d: &Arc<Device>, format: vk::Format, size: u32, layers: u32, mips: u32) -> Image {
    let depth = larp_vk::format::is_depth(format);
    Image::committed(
        d,
        ImageDesc {
            dim: vk::ImageType::TYPE_2D,
            format,
            width: size,
            height: size,
            depth_or_layers: layers,
            mips,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: false,
            depth_stencil: depth,
            unordered_access: false,
            shader_resource: true,
        },
    )
    .unwrap()
}

fn upload(d: &Arc<Device>, bytes: &[u8]) -> Buffer {
    let b = Buffer::committed(d, HeapKind::Upload, bytes.len() as u64).unwrap();
    // SAFETY: a new buffer no queue has.
    unsafe { b.mapped() }.unwrap().copy_from_slice(bytes);
    b
}

fn transition(list: &mut List, image: &Image, before: State, after: State) {
    list.barrier(&[Barrier::Image {
        image,
        before,
        after,
        mips: None,
        layers: None,
    }]);
}

fn footprint(offset: u64, size: u32, texel: u32) -> Footprint {
    Footprint {
        offset,
        row_pitch: size * texel,
        width: size,
        height: size,
        depth: 1,
        slice_height: 0,
    }
}

/// Ends and runs the list, waiting for it.
fn run(d: &Arc<Device>, list: &mut List) {
    list.end().unwrap();
    let done = Fence::new(d, 0).unwrap();
    d.queue(QueueKind::Graphics)
        .submit(d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
}

fn words(b: &Buffer) -> Vec<u32> {
    // SAFETY: the list that wrote it has run.
    let m = unsafe { b.mapped() }.unwrap();
    m.chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn a_region_lands_at_its_offset_and_nothing_else_moves() {
    let Some(d) = common::device() else { return };
    let r32 = format::resource(42).unwrap();
    let (from, to) = (texture(&d, r32, 8, 1, 1), texture(&d, r32, 8, 1, 1));
    let source: Vec<u8> = (0..64u32).flat_map(|i| (0x100 + i).to_le_bytes()).collect();
    let up = upload(&d, &[source, vec![0; 256]].concat());
    let back = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    for (t, offset) in [(&from, 0), (&to, 256)] {
        transition(&mut list, t, State::Undefined, State::CopyDest);
        let fp = footprint(offset, 8, 4);
        list.copy_buffer_to_image(t, (0, 0, COLOR), vk::Offset3D::default(), &up, fp)
            .unwrap();
    }
    transition(&mut list, &from, State::CopyDest, State::CopySource);
    // Texels x 2..6, y 1..4 to (3, 4).
    let region = Box3 {
        left: 2,
        top: 1,
        front: 0,
        right: 6,
        bottom: 4,
        back: 1,
    };
    let at = vk::Offset3D { x: 3, y: 4, z: 0 };
    list.copy_image(&to, (0, 0, COLOR), at, &from, (0, 0, COLOR), Some(region))
        .unwrap();
    transition(&mut list, &to, State::CopyDest, State::CopySource);
    list.copy_image_to_buffer(
        &back,
        footprint(0, 8, 4),
        &to,
        (0, 0, COLOR),
        vk::Offset3D::default(),
    )
    .unwrap();
    run(&d, &mut list);
    let got = words(&back);
    for y in 0..8 {
        for x in 0..8 {
            let inside = (3..7).contains(&x) && (4..7).contains(&y);
            let want = if inside {
                0x100 + (y - 4 + 1) * 8 + (x - 3 + 2)
            } else {
                0
            };
            assert_eq!(got[(y * 8 + x) as usize], want, "({x}, {y})");
        }
    }
    common::no_validation_errors(&d);
}

/// A box of a volume's rows to and from a footprint of the whole volume: slices lie the
/// footprint's height apart, not the box's.
#[test]
fn boxes_of_volumes_keep_the_footprints_slices() {
    let Some(d) = common::device() else { return };
    let r32 = format::resource(42).unwrap();
    let volume = || {
        Image::committed(
            &d,
            ImageDesc {
                dim: vk::ImageType::TYPE_3D,
                format: r32,
                width: 4,
                height: 4,
                depth_or_layers: 2,
                mips: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                render_target: false,
                depth_stencil: false,
                unordered_access: false,
                shader_resource: true,
            },
        )
        .unwrap()
    };
    let (from, to) = (volume(), volume());
    let whole = Footprint {
        depth: 2,
        ..footprint(0, 4, 4)
    };
    // Rows 1 and 2 of both slices.
    let rows = Footprint {
        offset: 16,
        height: 2,
        slice_height: 4,
        ..whole
    };
    let source: Vec<u8> = (0..32u32).flat_map(|i| (0x100 + i).to_le_bytes()).collect();
    let up = upload(&d, &[source, vec![0; 128]].concat());
    let back = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    let at_row_1 = vk::Offset3D { x: 0, y: 1, z: 0 };
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    transition(&mut list, &from, State::Undefined, State::CopyDest);
    transition(&mut list, &to, State::Undefined, State::CopyDest);
    list.copy_buffer_to_image(&from, (0, 0, COLOR), vk::Offset3D::default(), &up, whole)
        .unwrap();
    // Zeros everywhere in `to`, then the box from the footprint.
    let zeros = Footprint {
        offset: 128,
        ..whole
    };
    list.copy_buffer_to_image(&to, (0, 0, COLOR), vk::Offset3D::default(), &up, zeros)
        .unwrap();
    list.copy_buffer_to_image(&to, (0, 0, COLOR), at_row_1, &up, rows)
        .unwrap();
    transition(&mut list, &from, State::CopyDest, State::CopySource);
    transition(&mut list, &to, State::CopyDest, State::CopySource);
    list.copy_image_to_buffer(&back, whole, &to, (0, 0, COLOR), vk::Offset3D::default())
        .unwrap();
    // The box out of `from`, into the second half's footprint of the whole volume.
    let back_rows = Footprint {
        offset: 128 + 16,
        ..rows
    };
    list.copy_image_to_buffer(&back, back_rows, &from, (0, 0, COLOR), at_row_1)
        .unwrap();
    run(&d, &mut list);
    let got = words(&back);
    for z in 0..2 {
        for y in 0..4 {
            for x in 0..4 {
                let i = z * 16 + y * 4 + x;
                let want = if (1..3).contains(&y) { 0x100 + i } else { 0 };
                assert_eq!(got[i as usize], want, "uploaded ({x}, {y}, {z})");
                if (1..3).contains(&y) {
                    assert_eq!(got[32 + i as usize], 0x100 + i, "read back ({x}, {y}, {z})");
                }
            }
        }
    }
    common::no_validation_errors(&d);
}

#[test]
fn copy_resource_copies_every_mip_and_layer() {
    let Some(d) = common::device() else { return };
    let r32 = format::resource(42).unwrap();
    let (layers, mips) = (2u32, 3u32);
    let (from, to) = (
        texture(&d, r32, 8, layers, mips),
        texture(&d, r32, 8, layers, mips),
    );
    // Each subresource's texels: its mip, its layer, its index.
    let subs: Vec<(u32, u32)> = (0..mips)
        .flat_map(|m| (0..layers).map(move |l| (m, l)))
        .collect();
    let mut bytes = Vec::new();
    let mut at = Vec::new();
    for &(m, l) in &subs {
        let size = 8 >> m;
        at.push(bytes.len() as u64);
        for i in 0..size * size {
            bytes.extend((m << 24 | l << 16 | i).to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(16), 0);
    }
    let up = upload(&d, &bytes);
    let back = Buffer::committed(&d, HeapKind::Readback, bytes.len() as u64).unwrap();
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    transition(&mut list, &from, State::Undefined, State::CopyDest);
    transition(&mut list, &to, State::Undefined, State::CopyDest);
    for (&(m, l), &offset) in subs.iter().zip(&at) {
        let fp = footprint(offset, 8 >> m, 4);
        list.copy_buffer_to_image(&from, (m, l, COLOR), vk::Offset3D::default(), &up, fp)
            .unwrap();
    }
    transition(&mut list, &from, State::CopyDest, State::CopySource);
    list.copy_resource(&to, &from).unwrap();
    transition(&mut list, &to, State::CopyDest, State::CopySource);
    for (&(m, l), &offset) in subs.iter().zip(&at) {
        let fp = footprint(offset, 8 >> m, 4);
        list.copy_image_to_buffer(&back, fp, &to, (m, l, COLOR), vk::Offset3D::default())
            .unwrap();
    }
    run(&d, &mut list);
    // SAFETY: the list has run.
    let got = unsafe { back.mapped() }.unwrap();
    assert!(got == &bytes[..]);
    common::no_validation_errors(&d);
}

#[test]
fn depth_copies_to_color_and_back() {
    let Some(d) = common::device() else { return };
    let d32 = format::depth(&d, 40).unwrap();
    let r32f = format::resource(41).unwrap();
    let depth = texture(&d, d32, 8, 1, 1);
    let color = texture(&d, r32f, 8, 1, 1);
    let dsv = ImageView::whole(&depth, 0, ViewUse::Depth).unwrap();
    let up = upload(&d, &[0.75f32.to_le_bytes(); 64].concat());
    let back = Buffer::committed(&d, HeapKind::Readback, 512).unwrap();
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    // Depth 0.25 to color.
    transition(&mut list, &depth, State::Undefined, State::DepthWrite);
    list.clear_depth(&dsv, Some(0.25), None, &[]);
    transition(&mut list, &depth, State::DepthWrite, State::CopySource);
    transition(&mut list, &color, State::Undefined, State::CopyDest);
    let origin = vk::Offset3D::default();
    list.copy_image(&color, (0, 0, COLOR), origin, &depth, (0, 0, DEPTH), None)
        .unwrap();
    transition(&mut list, &color, State::CopyDest, State::CopySource);
    list.copy_image_to_buffer(&back, footprint(0, 8, 4), &color, (0, 0, COLOR), origin)
        .unwrap();
    // Color 0.75 to depth.
    transition(&mut list, &color, State::CopySource, State::CopyDest);
    list.copy_buffer_to_image(&color, (0, 0, COLOR), origin, &up, footprint(0, 8, 4))
        .unwrap();
    transition(&mut list, &color, State::CopyDest, State::CopySource);
    transition(&mut list, &depth, State::CopySource, State::CopyDest);
    list.copy_image(&depth, (0, 0, DEPTH), origin, &color, (0, 0, COLOR), None)
        .unwrap();
    transition(&mut list, &depth, State::CopyDest, State::CopySource);
    list.copy_image_to_buffer(&back, footprint(256, 8, 4), &depth, (0, 0, DEPTH), origin)
        .unwrap();
    run(&d, &mut list);
    let got = words(&back);
    assert!(
        got[..64].iter().all(|&w| f32::from_bits(w) == 0.25),
        "{got:?}"
    );
    assert!(
        got[64..].iter().all(|&w| f32::from_bits(w) == 0.75),
        "{got:?}"
    );
    common::no_validation_errors(&d);
}

#[test]
fn compressed_blocks_copy_to_texels_of_their_size() {
    let Some(d) = common::device() else { return };
    let bc1 = format::resource(71).unwrap();
    let rg32 = format::resource(17).unwrap();
    if d.format_features(bc1).optimal_tiling_features.is_empty() {
        eprintln!("skipped: no BC1 textures");
        return;
    }
    // An 8 x 8 BC1 texture: 2 x 2 blocks of 8 bytes; a 2 x 2 texture of 8-byte texels.
    let blocks: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
    let (from, to) = (texture(&d, bc1, 8, 1, 1), texture(&d, rg32, 2, 1, 1));
    let up = upload(&d, &blocks);
    let back = Buffer::committed(&d, HeapKind::Readback, 32).unwrap();
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    transition(&mut list, &from, State::Undefined, State::CopyDest);
    let blocks_fp = Footprint {
        offset: 0,
        row_pitch: 16,
        width: 8,
        height: 8,
        depth: 1,
        slice_height: 0,
    };
    let origin = vk::Offset3D::default();
    list.copy_buffer_to_image(&from, (0, 0, COLOR), origin, &up, blocks_fp)
        .unwrap();
    transition(&mut list, &from, State::CopyDest, State::CopySource);
    transition(&mut list, &to, State::Undefined, State::CopyDest);
    list.copy_resource(&to, &from).unwrap_err();
    list.copy_image(&to, (0, 0, COLOR), origin, &from, (0, 0, COLOR), None)
        .unwrap();
    transition(&mut list, &to, State::CopyDest, State::CopySource);
    list.copy_image_to_buffer(&back, footprint(0, 2, 8), &to, (0, 0, COLOR), origin)
        .unwrap();
    run(&d, &mut list);
    // SAFETY: the list has run.
    assert!(unsafe { back.mapped() }.unwrap() == &blocks[..]);
    common::no_validation_errors(&d);
}

/// The small mips of a block-compressed texture (2 x 2, 1 x 1) copy as the whole block D3D12's
/// footprints give them, to and from buffers and as boxes between textures.
#[test]
fn small_mips_copy_as_whole_blocks() {
    let Some(d) = common::device() else { return };
    let bc1 = format::resource(71).unwrap();
    if d.format_features(bc1).optimal_tiling_features.is_empty() {
        eprintln!("skipped: no BC1 textures");
        return;
    }
    // 8 x 8, 4 x 4, 2 x 2 and 1 x 1: 4, 1, 1 and 1 blocks of 8 bytes, each mip 512 bytes apart.
    let (texture, copy) = (texture(&d, bc1, 8, 1, 4), texture(&d, bc1, 8, 1, 4));
    let blocks: Vec<u8> = (0..56u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
    let mut source = vec![0; 2048];
    let mips = [(0, 8), (32, 4), (40, 4), (48, 4)];
    for (mip, &(from, _)) in mips.iter().enumerate() {
        let bytes = if mip == 0 { 32 } else { 8 };
        source[mip * 512..][..bytes].copy_from_slice(&blocks[from..][..bytes]);
    }
    let up = upload(&d, &source);
    let back = Buffer::committed(&d, HeapKind::Readback, 2048).unwrap();
    let origin = vk::Offset3D::default();
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    transition(&mut list, &texture, State::Undefined, State::CopyDest);
    let fp = |mip: usize| Footprint {
        offset: mip as u64 * 512,
        row_pitch: 256,
        width: mips[mip].1,
        height: mips[mip].1,
        depth: 1,
        slice_height: 0,
    };
    for mip in 0..4 {
        list.copy_buffer_to_image(&texture, (mip as u32, 0, COLOR), origin, &up, fp(mip))
            .unwrap();
    }
    transition(&mut list, &texture, State::CopyDest, State::CopySource);
    transition(&mut list, &copy, State::Undefined, State::CopyDest);
    for mip in 0..4 {
        let size = mips[mip].1;
        let whole = Box3 {
            left: 0,
            top: 0,
            front: 0,
            right: size,
            bottom: size,
            back: 1,
        };
        let sub = (mip as u32, 0, COLOR);
        list.copy_image(&copy, sub, origin, &texture, sub, Some(whole))
            .unwrap();
    }
    transition(&mut list, &copy, State::CopyDest, State::CopySource);
    for mip in 0..4 {
        list.copy_image_to_buffer(&back, fp(mip), &copy, (mip as u32, 0, COLOR), origin)
            .unwrap();
    }
    run(&d, &mut list);
    // SAFETY: the list has run.
    let got = unsafe { back.mapped() }.unwrap();
    for (mip, &(from, _)) in mips.iter().enumerate() {
        let n = if mip == 0 { 16 } else { 8 };
        assert_eq!(got[mip * 512..][..n], blocks[from..][..n], "mip {mip}");
    }
    common::no_validation_errors(&d);
}

/// Barriers held until the next command and recorded as one: a texture discarded (an enhanced
/// barrier from `LAYOUT_UNDEFINED`), filled by a copy, then two ordering barriers in a row and a
/// second discard of it held behind them (recorded before it, as its own), and copies on.
#[test]
fn held_barriers_order_copies_and_discards() {
    let Some(d) = common::device() else { return };
    let r32 = format::resource(42).unwrap();
    let t = texture(&d, r32, 4, 1, 1);
    let other = texture(&d, r32, 4, 1, 1);
    let source: Vec<u8> = (0..16u32).flat_map(|i| (0x200 + i).to_le_bytes()).collect();
    let up = upload(&d, &source);
    let back = Buffer::committed(&d, HeapKind::Readback, 64).unwrap();
    let copy = (
        vk::PipelineStageFlags2::ALL_TRANSFER,
        vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
    );
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    list.memory_barrier_discarding(copy, copy, &[(&t, None, None), (&other, None, None)]);
    list.copy_buffer_to_image(
        &t,
        (0, 0, COLOR),
        vk::Offset3D::default(),
        &up,
        footprint(0, 4, 4),
    )
    .unwrap();
    // Two in a row and a discard of `other` again: held, then recorded as one before the copy.
    list.memory_barrier(copy, copy);
    list.memory_barrier(copy, copy);
    list.memory_barrier_discarding(copy, copy, &[(&other, None, None)]);
    list.copy_image(
        &other,
        (0, 0, COLOR),
        vk::Offset3D::default(),
        &t,
        (0, 0, COLOR),
        None,
    )
    .unwrap();
    list.memory_barrier(copy, copy);
    list.copy_image_to_buffer(
        &back,
        footprint(0, 4, 4),
        &other,
        (0, 0, COLOR),
        vk::Offset3D::default(),
    )
    .unwrap();
    run(&d, &mut list);
    let want: Vec<u32> = (0..16).map(|i| 0x200 + i).collect();
    assert_eq!(words(&back), want);
    common::no_validation_errors(&d);
}
