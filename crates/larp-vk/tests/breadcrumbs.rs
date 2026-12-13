//! Crash breadcrumbs: lists mark the commands they run; a list held back says none began, one
//! that ran says all ended, and draws are marked inside rendering passes as well.

mod common;

use std::time::Duration;

use common::target::*;
use larp_vk::{
    Barrier, Buffer, DeviceOptions, Fence, GraphicsDesc, HeapKind, List, Pipeline, QueueKind, State,
};

fn device() -> Option<std::sync::Arc<larp_vk::Device>> {
    let d = common::device_with(DeviceOptions {
        breadcrumbs: true,
        ..Default::default()
    })?;
    assert!(d.caps.breadcrumbs);
    eprintln!(
        "markers by the pipeline: {}, fault reports: {}",
        d.caps.buffer_marker, d.caps.device_fault
    );
    Some(d)
}

#[test]
fn a_list_held_back_has_begun_nothing_and_one_that_ran_has_ended_everything() {
    let Some(d) = device() else { return };
    let a = Buffer::committed(&d, HeapKind::Default, 4096).unwrap();
    let b = Buffer::committed(&d, HeapKind::Default, 4096).unwrap();
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    let to = |buffer, before, after| Barrier::Buffer {
        buffer,
        before,
        after,
    };
    list.fill(&a, 0, 4096, 7);
    list.barrier(&[to(&a, State::UnorderedAccess, State::CopySource)]);
    list.copy_buffer(&b, 0, &a, 0, 4096);
    list.barrier(&[
        to(&a, State::CopySource, State::CopyDest),
        to(&b, State::CopyDest, State::CopySource),
    ]);
    list.copy_buffer(&a, 0, &b, 0, 2048);
    list.end().unwrap();
    let gate = Fence::new(&d, 0).unwrap();
    let done = Fence::new(&d, 0).unwrap();
    d.queue(QueueKind::Graphics)
        .submit(&d, &[list.raw], &[(&gate, 1)], &[(&done, 1)])
        .unwrap();
    let held = list.breadcrumbs().unwrap();
    assert_eq!(
        held.ops,
        [
            "ClearUnorderedAccessViewUint",
            "CopyBufferRegion",
            "CopyBufferRegion"
        ]
    );
    assert_eq!((held.begun, held.ended), (0, 0));
    assert_eq!(held.to_string(), "none of 3 commands begun");
    // (a list held at its gate has begun nothing: no list the loss of the device would catch)
    assert!(d.lost_lists().is_empty());
    gate.signal(1).unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(10))).unwrap());
    let ran = list.breadcrumbs().unwrap();
    assert!(ran.complete(), "{ran}");
    assert_eq!(ran.to_string(), "all 3 commands ended");
    assert!(d.lost_lists().is_empty());
    // nothing was lost: no fault to report
    assert_eq!(d.fault_report(), None);
    // a list begun again starts counting again
    list.begin().unwrap();
    list.end().unwrap();
    assert_eq!(list.breadcrumbs().unwrap().ops.len(), 0);
    common::no_validation_errors(&d);
}

#[test]
fn draws_are_marked_and_still_draw() {
    let Some(d) = device() else { return };
    let mut s = setup_on(d);
    let rgba8 = s.target.desc.format;
    let pipeline = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(triangle_vs()),
            pixel: Some(color_ps()),
            targets: &[rgba8],
            ..Default::default()
        },
    )
    .unwrap();
    s.d.name_pipeline(pipeline.raw, "[vertex 1, pixel 2]");
    let user = ring(&s.d, &[([1.0, 0.0, 0.0, 1.0], 0.5)]);
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    s.list.draw(3, 1, 0, 0);
    s.list.draw(3, 1, 0, 0);
    let (d, texels, list) = s.finish_keeping_list();
    assert_eq!(texels.iter().filter(|&&t| t == RED).count(), 28);
    let crumbs = list.breadcrumbs().unwrap();
    assert_eq!(
        crumbs.ops,
        [
            "ClearRenderTargetView",
            "DrawInstanced [vertex 1, pixel 2]",
            "DrawInstanced [vertex 1, pixel 2]",
            "CopyTextureRegion"
        ]
    );
    assert!(crumbs.complete(), "{crumbs}");
    common::no_validation_errors(&d);
}
