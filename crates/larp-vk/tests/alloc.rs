//! Textures placed in the allocator's heaps (`TextureHeaps`, in place of D3D12 Memory
//! Allocator): which pool and heap each goes to, what is counted, pieces given back, and
//! textures sharing a heap keeping their own texels.

mod common;

use std::time::Duration;

use larp_vk::{
    Barrier, Buffer, Fence, Footprint, HeapKind, How, ImageDesc, List, QueueKind, State,
    TextureHeaps, format, vk,
};

const BLOCK: u64 = 4 << 20;

fn desc(size: u32, target: bool) -> ImageDesc {
    ImageDesc {
        dim: vk::ImageType::TYPE_2D,
        format: format::resource(28).unwrap(),
        width: size,
        height: size,
        depth_or_layers: 1,
        mips: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        render_target: target,
        depth_stencil: false,
        unordered_access: false,
        shader_resource: true,
    }
}

#[test]
fn textures_go_to_their_pools_and_their_pieces_come_back() {
    let Some(d) = common::device() else { return };
    let heaps = TextureHeaps::new(&d, BLOCK);
    // No heap yet and no leave to make one: made all the same, and said.
    let (small, p) = heaps.texture(desc(32, false), false).unwrap();
    assert!(p.small);
    assert_eq!(p.how, How::PastTarget);
    // Room in the small textures' heap: no new one, leave or not.
    let (small2, p) = heaps.texture(desc(16, false), false).unwrap();
    assert_eq!((p.how, p.small), (How::InHeap, true));
    assert!(std::ptr::eq(
        small.place().0.as_ref(),
        small2.place().0.as_ref()
    ));
    assert!(small2.place().1 >= small.place().1 + 32 * 32 * 4);
    // 512 x 512: not small; a target is never small.
    let (large, p) = heaps.texture(desc(512, false), true).unwrap();
    assert_eq!((p.how, p.small), (How::InHeap, false));
    assert!(!std::ptr::eq(
        large.place().0.as_ref(),
        small.place().0.as_ref()
    ));
    let (target, p) = heaps.texture(desc(32, true), true).unwrap();
    assert!(!p.small);
    assert!(std::ptr::eq(
        target.place().0.as_ref(),
        large.place().0.as_ref()
    ));
    // Larger than a heap: a heap of its own.
    let (huge, p) = heaps.texture(desc(2048, false), true).unwrap();
    assert_eq!(p.how, How::OwnHeap);
    assert!(huge.heap.size > BLOCK);
    let b = heaps.bytes();
    assert_eq!(b.blocks, 2);
    assert_eq!(b.block_bytes, 2 * BLOCK);
    assert_eq!(b.all, 2 * BLOCK + huge.heap.size);
    let pieces: u64 = [&small, &small2, &large, &target]
        .iter()
        .map(|t| larp_vk::Image::allocation(&d, &t.desc).0)
        .sum();
    assert_eq!(b.taken, pieces + huge.heap.size);
    // Dropped, their pieces come back; the empty heaps stay (each pool's one).
    drop((small, small2, large, target, huge));
    let b = heaps.bytes();
    assert_eq!((b.taken, b.blocks, b.all), (0, 2, 2 * BLOCK));
    // A pool full without leave to grow: a heap past the target.
    let mut kept = Vec::new();
    let mut past = 0;
    for _ in 0..6 {
        let (t, p) = heaps.texture(desc(512, false), false).unwrap();
        past += u32::from(p.how == How::PastTarget);
        kept.push(t);
    }
    assert!(past >= 1, "a 4 MiB heap holds at most four 1 MiB textures");
    assert!(heaps.bytes().blocks >= 3);
    drop(kept);
    // Back to one empty heap a pool.
    assert_eq!(heaps.bytes().blocks, 2);
    common::no_validation_errors(&d);
}

#[test]
fn textures_sharing_a_heap_keep_their_own_texels() {
    let Some(d) = common::device() else { return };
    let heaps = TextureHeaps::new(&d, BLOCK);
    let n = 64u32;
    let textures: Vec<_> = (0..3)
        .map(|_| heaps.texture(desc(n, false), true).unwrap().0)
        .collect();
    assert!(
        textures
            .windows(2)
            .all(|w| std::ptr::eq(w[0].place().0.as_ref(), w[1].place().0.as_ref()))
    );
    let bytes = u64::from(n * n * 4);
    let upload = Buffer::committed(&d, HeapKind::Upload, bytes * 3).unwrap();
    let readback = Buffer::committed(&d, HeapKind::Readback, bytes * 3).unwrap();
    // SAFETY: new buffers no queue has.
    let m = unsafe { upload.mapped() }.unwrap();
    for (i, w) in m.chunks_exact_mut(4).enumerate() {
        let t = i as u32 / (n * n);
        w.copy_from_slice(&(0xA000_0000 | t << 16 | (i as u32 & 0xFFFF)).to_le_bytes());
    }
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    let footprint = |i: u64| Footprint {
        offset: bytes * i,
        row_pitch: n * 4,
        width: n,
        height: n,
        depth: 1,
        slice_height: 0,
    };
    let all = (0, 0, vk::ImageAspectFlags::COLOR);
    for (i, t) in textures.iter().enumerate() {
        list.barrier(&[Barrier::Image {
            image: t,
            before: State::Undefined,
            after: State::CopyDest,
            mips: None,
            layers: None,
        }]);
        list.copy_buffer_to_image(
            t,
            all,
            vk::Offset3D::default(),
            &upload,
            footprint(i as u64),
        )
        .unwrap();
    }
    for (i, t) in textures.iter().enumerate() {
        list.barrier(&[Barrier::Image {
            image: t,
            before: State::CopyDest,
            after: State::CopySource,
            mips: None,
            layers: None,
        }]);
        list.copy_image_to_buffer(
            &readback,
            footprint(i as u64),
            t,
            all,
            vk::Offset3D::default(),
        )
        .unwrap();
    }
    list.end().unwrap();
    let done = Fence::new(&d, 0).unwrap();
    d.queue(QueueKind::Graphics)
        .submit(&d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
    // SAFETY: the copies are done.
    let back = unsafe { readback.mapped() }.unwrap();
    assert!(
        back == &m[..],
        "a texture's texels were overwritten by another's"
    );
    drop(textures);
    common::no_validation_errors(&d);
}

#[test]
fn the_budget_is_the_systems() {
    let Some(d) = common::device() else { return };
    match d.memory_budget() {
        Some(b) => {
            eprintln!("budget: {b:?}");
            assert!(b.local.0 > 0 || b.shared.0 > 0);
        }
        None => assert!(!d.caps.memory_budget),
    }
}
