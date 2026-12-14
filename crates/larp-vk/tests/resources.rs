//! Resources: buffers found by address while they live, textures listed once for their first
//! layout.

mod common;

use larp_vk::{Buffer, HeapKind, Image, ImageDesc, Memory, Resource, vk};

#[test]
fn a_buffer_is_found_by_any_address_in_it_while_it_lives() {
    let Some(d) = common::device() else { return };
    let a = Resource::new(
        &d,
        Memory::Buffer(Buffer::committed(&d, HeapKind::Default, 4096).unwrap()),
    );
    let b = Resource::new(
        &d,
        Memory::Buffer(Buffer::committed(&d, HeapKind::Default, 256).unwrap()),
    );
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
    let desc = ImageDesc {
        dim: vk::ImageType::TYPE_2D,
        format: vk::Format::R8G8B8A8_UNORM,
        width: 4,
        height: 4,
        depth_or_layers: 1,
        mips: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        render_target: false,
        depth_stencil: false,
        unordered_access: false,
        shader_resource: true,
    };
    let t = Resource::new(&d, Memory::Image(Image::committed(&d, desc).unwrap()));
    assert!(d.has_new_textures());
    let taken = d.take_new_textures();
    assert_eq!(taken.len(), 1);
    assert!(std::sync::Arc::ptr_eq(&taken[0], &t));
    assert!(!d.has_new_textures() && d.take_new_textures().is_empty());
    assert!(d.buffer_at(0).is_none() && t.address == 0);
}
