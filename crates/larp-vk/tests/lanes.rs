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
