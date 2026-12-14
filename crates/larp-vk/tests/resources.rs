//! Resources: buffers found by address while they live, textures listed once for their first
//! layout.

mod common;

use larp_vk::{HeapKind, Place, Resource, ResourceDesc};

#[test]
fn a_buffer_is_found_by_any_address_in_it_while_it_lives() {
    let Some(d) = common::device() else { return };
    let buffer = |size| {
        let desc = ResourceDesc::buffer(size, 0);
        Resource::made(&d, &desc, Place::Committed(HeapKind::Default)).unwrap()
    };
    let (a, b) = (buffer(4096), buffer(256));
    for (r, size) in [(&a, 4096), (&b, 256)] {
        let (found, offset) = d.buffer_at(r.address).expect("its first byte");
        assert!(std::sync::Arc::ptr_eq(&found, r));
        assert_eq!(offset, 0);
        let (found, offset) = d.buffer_at(r.address + size - 1).expect("its last byte");
        assert!(std::sync::Arc::ptr_eq(&found, r));
        assert_eq!(offset, size - 1);
    }
    let gone = b.address;
    drop(b);
    assert!(
        d.buffer_at(gone)
            .is_none_or(|(r, _)| std::sync::Arc::ptr_eq(&r, &a))
    );
}

#[test]
fn a_new_texture_is_listed_once() {
    let Some(d) = common::device() else { return };
    let _ = d.take_new_textures();
    let desc = ResourceDesc {
        dimension: 3, // 2D
        width: 4,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28, // R8G8B8A8_UNORM
        sample_count: 1,
        ..ResourceDesc::default()
    };
    let t = Resource::made(&d, &desc, Place::Committed(HeapKind::Default)).unwrap();
    assert_eq!(t.desc.alignment, 65536);
    assert!(d.has_new_textures());
    let taken = d.take_new_textures();
    assert_eq!(taken.len(), 1);
    assert!(std::sync::Arc::ptr_eq(&taken[0], &t));
    assert!(!d.has_new_textures() && d.take_new_textures().is_empty());
    assert!(d.buffer_at(0).is_none() && t.address == 0);
}

/// Typed views of a buffer at ever new places (a ring's): the views nothing holds are retired,
/// so the buffer keeps a bounded number however many were made; the one held is kept.
#[test]
fn typed_views_nothing_holds_are_retired() {
    let Some(d) = common::device() else { return };
    let desc = ResourceDesc::buffer(1 << 16, 0);
    let ring = Resource::made(&d, &desc, Place::Committed(HeapKind::Default)).unwrap();
    let view = |first: u64| {
        ring.buffer_view(larp_vk::vk::Format::R32_UINT, first * 16, 256, false)
            .unwrap()
    };
    let mut held = None;
    for first in 0..2000 {
        // (a slot holds the last view written to it)
        held = Some(view(first));
    }
    let kept = ring.views_kept();
    assert!(kept <= 512, "{kept} views kept of 2000 made");
    let again = view(1999);
    assert!(std::sync::Arc::ptr_eq(&again, held.as_ref().unwrap()));
    assert_eq!(ring.views_kept(), kept);
    drop((held, again));
    drop(d.take_unheld_views());
    common::no_validation_errors(&d);
}
