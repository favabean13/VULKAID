mod common;

use std::time::Duration;

use larp_vk::{Buffer, DescriptorHeaps, Fence, Heap, HeapKind, List, QueueKind, State, View, vk};

#[test]
fn a_device_opens_with_its_queues() {
    let Some(d) = common::device() else { return };
    eprintln!("{}: {:?}", d.name(), d.caps);
    for kind in [QueueKind::Graphics, QueueKind::Compute, QueueKind::Transfer] {
        assert_ne!(d.queue(kind).raw, vk::Queue::null());
    }
    common::no_validation_errors(&d);
}

#[test]
fn fences_rise_from_the_cpu_and_from_queues() {
    let Some(d) = common::device() else { return };
    let f = Fence::new(&d, 5).unwrap();
    assert_eq!(f.completed().unwrap(), 5);
    f.signal(7).unwrap();
    // (a lower value is left out, as the module says)
    f.signal(6).unwrap();
    assert_eq!(f.completed().unwrap(), 7);
    assert!(f.wait(7, Some(Duration::ZERO)).unwrap());
    assert!(!f.wait(8, Some(Duration::from_millis(10))).unwrap());
    // A queue waits on one fence and signals another: nothing runs until the first is set.
    let g = Fence::new(&d, 0).unwrap();
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    list.end().unwrap();
    d.queue(QueueKind::Graphics)
        .submit(&d, &[list.raw], &[(&f, 9)], &[(&g, 1)])
        .unwrap();
    assert!(!g.wait(1, Some(Duration::from_millis(50))).unwrap());
    f.signal(9).unwrap();
    assert!(g.wait(1, Some(Duration::from_secs(10))).unwrap());
    common::no_validation_errors(&d);
}

#[test]
fn buffers_placed_in_heaps_copy_on_the_card() {
    let Some(d) = common::device() else { return };
    let upload = Heap::new(&d, HeapKind::Upload, 1 << 20).unwrap();
    let card = Heap::new(&d, HeapKind::Default, 1 << 20).unwrap();
    let back = Buffer::committed(&d, HeapKind::Readback, 4096).unwrap();
    // Two buffers placed apart in one heap, one in another.
    let a = Buffer::placed(&upload, 0, 4096).unwrap();
    let b = Buffer::placed(&upload, 65536, 4096).unwrap();
    let c = Buffer::placed(&card, 0, 8192).unwrap();
    assert_ne!(a.address, 0);
    assert_eq!(
        b.address - a.address,
        65536,
        "placed buffers lie in the heap as placed"
    );
    // SAFETY: the buffers are new; no queue has them yet.
    for (i, w) in unsafe { a.mapped() }
        .unwrap()
        .chunks_exact_mut(4)
        .enumerate()
    {
        w.copy_from_slice(&(i as u32).to_le_bytes());
    }
    for (i, w) in unsafe { b.mapped() }
        .unwrap()
        .chunks_exact_mut(4)
        .enumerate()
    {
        w.copy_from_slice(&(1000 + i as u32).to_le_bytes());
    }
    let mut list = List::new(&d, QueueKind::Transfer).unwrap();
    list.begin().unwrap();
    list.copy_buffer(&c, 0, &a, 0, 4096);
    list.copy_buffer(&c, 4096, &b, 0, 4096);
    list.barrier(&[larp_vk::Barrier::Buffer {
        buffer: &c,
        before: State::CopyDest,
        after: State::CopySource,
    }]);
    // the second halves of each: words 512.. of a, then of b
    list.copy_buffer(&back, 0, &c, 2048, 2048);
    list.copy_buffer(&back, 2048, &c, 6144, 2048);
    list.end().unwrap();
    let done = Fence::new(&d, 0).unwrap();
    d.queue(QueueKind::Transfer)
        .submit(&d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(10))).unwrap());
    // SAFETY: the copy is done, and nothing else maps the buffer.
    let words: Vec<u32> = unsafe { back.mapped() }
        .unwrap()
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    assert_eq!(words[0], 512);
    assert_eq!(words[511], 1023);
    assert_eq!(words[512], 1512);
    assert_eq!(words[1023], 2023);
    common::no_validation_errors(&d);
}

#[test]
fn the_view_heap_takes_views_copies_and_nulls() {
    let Some(d) = common::device() else { return };
    eprintln!(
        "most views {}, samplers {}",
        DescriptorHeaps::most_views(&d),
        DescriptorHeaps::most_samplers(&d)
    );
    // A heap past the device's limit is refused, not cut short: its slots past the set's end
    // would be written out of bounds (NVIDIA's driver faulted at larp-gpu's 2^21-view probe).
    let most = DescriptorHeaps::most_views(&d);
    if let Some(over) = most.checked_add(1) {
        assert!(DescriptorHeaps::new(&d, over, 16).is_err());
    }
    let views = 100_000.min(most);
    let heaps =
        DescriptorHeaps::new(&d, views, 2048.min(DescriptorHeaps::most_samplers(&d))).unwrap();
    assert_eq!(heaps.views, views);
    let buffer = Buffer::committed(&d, HeapKind::Default, 1 << 16).unwrap();
    for slot in 0..64 {
        heaps.write_view(
            slot,
            &View::Bytes {
                buffer: buffer.raw,
                address: buffer.address,
                offset: u64::from(slot) * 256,
                range: 256,
            },
        );
    }
    // overlapping copies both ways, and a plain one
    heaps.copy_views(10, 0, 40);
    heaps.copy_views(0, 10, 40);
    heaps.copy_views(5000, 0, 64);
    heaps.null_views(5000, 8);
    let info = vk::SamplerCreateInfo::default();
    let sampler = unsafe { d.raw.create_sampler(&info, None) }.unwrap();
    heaps.write_sampler(7, sampler);
    heaps.copy_samplers(8, 7, 1);
    drop(heaps);
    unsafe { d.raw.destroy_sampler(sampler, None) };
    common::no_validation_errors(&d);
}
