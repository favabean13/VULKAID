//! Texture views by description ([`larp_vk::TexView`]): what the title's view words resolve to
//! against an image (counts to the end, component mapping, a depth format's aspect), and
//! [`larp_vk::View::image`] refusing a view of levels or layers the image does not have.

mod common;

use std::sync::Arc;

use larp_vk::{Device, IDENTITY_MAPPING, Image, ImageDesc, TexView, Texture, View, ViewUse, vk};

fn image(d: &Arc<Device>, dim: vk::ImageType, format: vk::Format, layers: u32, mips: u32) -> Image {
    let depth = larp_vk::format::is_depth(format);
    Image::committed(
        d,
        ImageDesc {
            dim,
            format,
            width: 64,
            height: 64,
            depth_or_layers: layers,
            mips,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: !depth,
            depth_stencil: depth,
            unordered_access: false,
            shader_resource: true,
        },
    )
    .unwrap()
}

fn of(m: vk::ComponentMapping) -> [vk::ComponentSwizzle; 4] {
    [m.r, m.g, m.b, m.a]
}

fn view(dim: vk::ImageViewType, mips: (u32, u32), layers: (u32, u32), used: ViewUse) -> TexView {
    TexView {
        format: 0,
        dim,
        mips,
        layers,
        mapping: IDENTITY_MAPPING,
        used,
        min_lod: 0,
    }
}

#[test]
fn counts_to_the_end_and_mappings_resolve() {
    let Some(d) = common::device() else { return };
    let i = image(&d, vk::ImageType::TYPE_2D, vk::Format::R8G8B8A8_UNORM, 4, 7);
    let all = view(
        vk::ImageViewType::TYPE_2D_ARRAY,
        (2, u32::MAX),
        (1, u32::MAX),
        ViewUse::Sampled,
    );
    let r = all.resolve(&i);
    assert_eq!((r.mips, r.layers), ((2, 5), (1, 3)));
    assert_eq!(r.format.format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!(r.format.aspect, vk::ImageAspectFlags::COLOR);
    use vk::ComponentSwizzle as S;
    assert_eq!(of(r.format.swizzle), [S::R, S::G, S::B, S::A]);
    // blue, green, red, one
    let bgr1 = TexView {
        mapping: 2 | 1 << 3 | 5 << 9 | 1 << 12,
        ..all
    };
    let bgr1 = bgr1.resolve(&i).format.swizzle;
    assert_eq!(of(bgr1), [S::B, S::G, S::R, S::ONE]);
    // (a storage view takes no mapping)
    let storage = TexView {
        used: ViewUse::Storage,
        mapping: 0,
        ..all
    };
    assert_eq!(of(storage.resolve(&i).format.swizzle), [S::IDENTITY; 4]);
    // D3D12's least level of detail: kept where past the first level, at most the last.
    let lod = |v: f32, used| {
        TexView {
            min_lod: v.to_bits(),
            used,
            mapping: 0,
            ..all
        }
        .resolve(&i)
        .min_lod
    };
    assert_eq!(lod(2.5, ViewUse::Sampled), 2.5);
    assert_eq!(lod(9.0, ViewUse::Sampled), 6.0);
    assert_eq!(lod(1.0, ViewUse::Sampled), 0.0);
    assert_eq!(lod(3.0, ViewUse::Storage), 0.0);
    let clamped = TexView {
        min_lod: 3.5f32.to_bits(),
        ..all
    }
    .resolve(&i);
    assert!(View::image(&i, clamped, false).is_ok());
    assert!(View::image(&i, r, false).is_ok());
}

#[test]
fn a_depth_texture_is_read_by_its_depth() {
    let Some(d) = common::device() else { return };
    let i = image(&d, vk::ImageType::TYPE_2D, vk::Format::D32_SFLOAT, 1, 1);
    let v = view(
        vk::ImageViewType::TYPE_2D,
        (0, u32::MAX),
        (0, 1),
        ViewUse::Sampled,
    );
    let r = v.resolve(&i);
    assert_eq!(r.format.aspect, vk::ImageAspectFlags::DEPTH);
    assert_eq!(r.mips, (0, 1));
}

#[test]
fn a_3d_target_sees_the_slices_of_its_level() {
    let Some(d) = common::device() else { return };
    let i = image(
        &d,
        vk::ImageType::TYPE_3D,
        vk::Format::R8G8B8A8_UNORM,
        16,
        3,
    );
    let v = view(
        vk::ImageViewType::TYPE_2D_ARRAY,
        (1, 1),
        (0, u32::MAX),
        ViewUse::Target,
    );
    assert_eq!(v.resolve(&i).layers, (0, 8));
    let sampled = view(
        vk::ImageViewType::TYPE_3D,
        (0, u32::MAX),
        (0, u32::MAX),
        ViewUse::Sampled,
    );
    assert_eq!(sampled.resolve(&i).layers, (0, 1));
}

#[test]
fn views_past_the_image_are_refused() {
    let Some(d) = common::device() else { return };
    let i = image(&d, vk::ImageType::TYPE_2D, vk::Format::R8G8B8A8_UNORM, 2, 3);
    let past_mips = view(vk::ImageViewType::TYPE_2D, (2, 2), (0, 1), ViewUse::Sampled);
    assert!(View::image(&i, past_mips.resolve(&i), false).is_err());
    let past_layers = view(
        vk::ImageViewType::TYPE_2D_ARRAY,
        (0, 1),
        (1, 2),
        ViewUse::Storage,
    );
    assert!(View::image(&i, past_layers.resolve(&i), true).is_err());
    let no_mips = view(
        vk::ImageViewType::TYPE_2D,
        (3, u32::MAX),
        (0, 1),
        ViewUse::Sampled,
    );
    assert!(View::image(&i, no_mips.resolve(&i), false).is_err());
}

#[test]
fn view_types_the_image_does_not_take_are_refused() {
    let Some(d) = common::device() else { return };
    use vk::ImageViewType as V;
    let cubes = image(
        &d,
        vk::ImageType::TYPE_2D,
        vk::Format::R8G8B8A8_UNORM,
        12,
        1,
    );
    let one = |dim, layers| view(dim, (0, 1), layers, ViewUse::Sampled).resolve(&cubes);
    assert!(View::image(&cubes, one(V::CUBE, (6, 6)), false).is_ok());
    assert!(View::image(&cubes, one(V::CUBE_ARRAY, (0, 2 * 6)), false).is_ok());
    assert!(View::image(&cubes, one(V::TYPE_2D, (3, 1)), false).is_ok());
    // a cube of five faces, a 2D view of two layers, a 3D view of a 2D image
    assert!(View::image(&cubes, one(V::CUBE, (0, 5)), false).is_err());
    assert!(View::image(&cubes, one(V::TYPE_2D, (0, 2)), false).is_err());
    assert!(View::image(&cubes, one(V::TYPE_3D, (0, 1)), false).is_err());
    // six layers that are not square are no cube
    let wide = Image::committed(
        &d,
        ImageDesc {
            width: 128,
            ..*cubes.desc()
        },
    )
    .unwrap();
    assert!(!wide.desc().cube_compatible());
    let cube = view(V::CUBE, (0, 1), (0, 6), ViewUse::Sampled).resolve(&wide);
    assert!(View::image(&wide, cube, false).is_err());
    let volume = image(&d, vk::ImageType::TYPE_3D, vk::Format::R8G8B8A8_UNORM, 8, 1);
    let flat = view(V::TYPE_2D, (0, 1), (0, 1), ViewUse::Sampled).resolve(&volume);
    assert!(View::image(&volume, flat, false).is_err());
    let whole = view(V::TYPE_3D, (0, 1), (0, 1), ViewUse::Sampled).resolve(&volume);
    assert!(View::image(&volume, whole, false).is_ok());
}
