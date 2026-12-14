//! D3D12's queue order on lanes: a `Wait` holds back the lane's later batches until its fence
//! is signalled (here from the CPU: a second lane may share the one queue of a software device,
//! where its signal would stand behind the wait), signals come in order, and an event is set
//! from the event thread once its fence is reached.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use larp_vk::{Fence, Lanes, QueueKind};

static SET: AtomicUsize = AtomicUsize::new(0);

fn set(arg: usize) {
    SET.store(arg, Ordering::SeqCst);
}

#[test]
fn a_wait_holds_the_lane_until_the_fence_is_signalled() {
    let Some(d) = common::device() else { return };
    let lanes = Lanes::new(&d).unwrap();
    let a = lanes.lane(QueueKind::Graphics).unwrap();
    let gate = Arc::new(Fence::new(&d, 0).unwrap());
    let done = Arc::new(Fence::new(&d, 0).unwrap());
    a.wait(&gate, 1);
    a.signal(&done, 1).unwrap();
    a.signal(&done, 2).unwrap();
    lanes.on_reached(&done, 2, set, 7);
    assert!(!done.wait(1, Some(Duration::from_millis(100))).unwrap());
    assert_eq!(lanes.completed(&done), 0);
    gate.signal(1).unwrap();
    lanes.wait(&done, 2).unwrap();
    assert_eq!(lanes.completed(&done), 2);
    let until = Instant::now() + Duration::from_secs(5);
    while SET.load(Ordering::SeqCst) != 7 {
        assert!(Instant::now() < until, "the event was not set");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(a.flushed().unwrap(), a.sent());
    lanes.alive().unwrap();
}

/// Two lanes of one kind, each on a Vulkan queue of its own: the first waits for what the
/// second signals only afterwards (on one shared queue, the first would hold the second's
/// signal back for good). With `textures`, two new textures' first layouts go with the lanes'
/// next batches, which must not tie the two together either.
fn crossed(textures: bool) {
    let Some(d) = common::device_with(larp_vk::DeviceOptions {
        spare_queues: larp_vk::SpareQueues {
            graphics: 4,
            compute: 4,
        },
        ..Default::default()
    }) else {
        return;
    };
    if d.spare(QueueKind::Graphics).is_empty() {
        eprintln!("skipped: the device has one graphics queue");
        return;
    }
    let lanes = Lanes::new(&d).unwrap();
    let first = lanes.lane(QueueKind::Graphics).unwrap();
    let second = lanes.lane(QueueKind::Graphics).unwrap();
    let texture = || {
        let desc = larp_vk::ResourceDesc {
            dimension: 3, // 2D
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // R8G8B8A8_UNORM
            sample_count: 1,
            ..Default::default()
        };
        larp_vk::Resource::made(
            &d,
            &desc,
            larp_vk::Place::Committed(larp_vk::HeapKind::Default),
        )
        .unwrap()
    };
    let _textures = textures.then(|| (texture(), texture()));
    let gate = Arc::new(Fence::new(&d, 0).unwrap());
    let done = Arc::new(Fence::new(&d, 0).unwrap());
    first.wait(&gate, 1);
    first.signal(&done, 1).unwrap();
    second.signal(&gate, 1).unwrap();
    assert!(
        done.wait(1, Some(Duration::from_secs(10))).unwrap(),
        "the lanes wait for each other"
    );
    lanes.alive().unwrap();
    drop((first, second));
    common::no_validation_errors(&d);
}

#[test]
fn a_lane_waits_for_a_fence_another_lane_of_its_kind_signals_later() {
    crossed(false);
}

#[test]
fn first_layouts_of_new_textures_hold_no_lane_on_another_lanes_wait() {
    crossed(true);
}
