//! DXGI formats as Vulkan formats.
//!
//! D3D12 names a resource's format once, often typeless, and each view picks a typed member of
//! its family. Images here are made `MUTABLE_FORMAT`, so a view may do the same: the image takes
//! [`resource`]'s pick for the family and each view [`view`]'s. Depth formats are the exception:
//! a depth image is made with its depth format ([`depth`]), and views of it read one aspect.

use ash::vk;

use crate::device::Device;

const IDENTITY: vk::ComponentMapping = vk::ComponentMapping {
    r: vk::ComponentSwizzle::IDENTITY,
    g: vk::ComponentSwizzle::IDENTITY,
    b: vk::ComponentSwizzle::IDENTITY,
    a: vk::ComponentSwizzle::IDENTITY,
};

/// A view's format: the Vulkan format, the aspect it reads, and the swizzle that makes the
/// Vulkan format read as the DXGI one (`B8G8R8X8` reads alpha as one, `A8` its one channel as
/// alpha).
#[derive(Debug, Clone, Copy)]
pub struct ViewFormat {
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub swizzle: vk::ComponentMapping,
}

/// The format of a buffer view, vertex input or render target of DXGI format `dxgi`, and of an
/// image made with it (typeless ones as a member of their family). `None`: no Vulkan format
/// (video formats, `R1_UNORM`, the packed 4:2:2 ones), or `UNKNOWN`.
pub fn resource(dxgi: u32) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match dxgi {
        1 | 3 => F::R32G32B32A32_UINT,
        2 => F::R32G32B32A32_SFLOAT,
        4 => F::R32G32B32A32_SINT,
        5 | 7 => F::R32G32B32_UINT,
        6 => F::R32G32B32_SFLOAT,
        8 => F::R32G32B32_SINT,
        9 | 10 => F::R16G16B16A16_SFLOAT,
        11 => F::R16G16B16A16_UNORM,
        12 => F::R16G16B16A16_UINT,
        13 => F::R16G16B16A16_SNORM,
        14 => F::R16G16B16A16_SINT,
        15 | 17 => F::R32G32_UINT,
        16 => F::R32G32_SFLOAT,
        18 => F::R32G32_SINT,
        // R32G8X24: only ever depth and stencil
        19..=22 => F::D32_SFLOAT_S8_UINT,
        23 | 24 | 89 => F::A2B10G10R10_UNORM_PACK32,
        25 => F::A2B10G10R10_UINT_PACK32,
        26 => F::B10G11R11_UFLOAT_PACK32,
        27 | 28 => F::R8G8B8A8_UNORM,
        29 => F::R8G8B8A8_SRGB,
        30 => F::R8G8B8A8_UINT,
        31 => F::R8G8B8A8_SNORM,
        32 => F::R8G8B8A8_SINT,
        33 | 34 => F::R16G16_SFLOAT,
        35 => F::R16G16_UNORM,
        36 => F::R16G16_UINT,
        37 => F::R16G16_SNORM,
        38 => F::R16G16_SINT,
        39 | 41 => F::R32_SFLOAT,
        40 => F::D32_SFLOAT,
        42 => F::R32_UINT,
        43 => F::R32_SINT,
        // R24G8: only ever depth and stencil
        44..=47 => F::D24_UNORM_S8_UINT,
        48 | 49 => F::R8G8_UNORM,
        50 => F::R8G8_UINT,
        51 => F::R8G8_SNORM,
        52 => F::R8G8_SINT,
        53 | 54 => F::R16_SFLOAT,
        55 => F::D16_UNORM,
        56 => F::R16_UNORM,
        57 => F::R16_UINT,
        58 => F::R16_SNORM,
        59 => F::R16_SINT,
        60 | 61 | 65 => F::R8_UNORM,
        62 => F::R8_UINT,
        63 => F::R8_SNORM,
        64 => F::R8_SINT,
        67 => F::E5B9G9R9_UFLOAT_PACK32,
        70 | 71 => F::BC1_RGBA_UNORM_BLOCK,
        72 => F::BC1_RGBA_SRGB_BLOCK,
        73 | 74 => F::BC2_UNORM_BLOCK,
        75 => F::BC2_SRGB_BLOCK,
        76 | 77 => F::BC3_UNORM_BLOCK,
        78 => F::BC3_SRGB_BLOCK,
        79 | 80 => F::BC4_UNORM_BLOCK,
        81 => F::BC4_SNORM_BLOCK,
        82 | 83 => F::BC5_UNORM_BLOCK,
        84 => F::BC5_SNORM_BLOCK,
        85 => F::R5G6B5_UNORM_PACK16,
        86 => F::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => F::B8G8R8A8_UNORM,
        91 | 93 => F::B8G8R8A8_SRGB,
        94 | 95 => F::BC6H_UFLOAT_BLOCK,
        96 => F::BC6H_SFLOAT_BLOCK,
        97 | 98 => F::BC7_UNORM_BLOCK,
        99 => F::BC7_SRGB_BLOCK,
        115 => F::A4R4G4B4_UNORM_PACK16,
        191 => F::R4G4B4A4_UNORM_PACK16,
        _ => return None,
    })
}

/// The format of an image made with `ALLOW_DEPTH_STENCIL` of DXGI format `dxgi` (its typeless
/// family or a depth member), as the device has it: `D24_UNORM_S8_UINT` is
/// `D32_SFLOAT_S8_UINT` where the device has no 24-bit depth (AMD's).
/// The planes of DXGI format `dxgi` (depth and stencil: two).
pub fn plane_count(dxgi: u32) -> u32 {
    match dxgi {
        19..=22 | 44..=47 => 2,
        _ => 1,
    }
}

pub fn depth(device: &Device, dxgi: u32) -> Option<vk::Format> {
    use vk::Format as F;
    let f = match dxgi {
        19..=22 => F::D32_SFLOAT_S8_UINT,
        39..=43 => F::D32_SFLOAT,
        44..=47 => F::D24_UNORM_S8_UINT,
        53..=59 => F::D16_UNORM,
        _ => return None,
    };
    Some(if f == F::D24_UNORM_S8_UINT && !device.supports_depth(f) {
        F::D32_SFLOAT_S8_UINT
    } else {
        f
    })
}

/// Whether `f` is a depth or stencil format.
pub fn is_depth(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        f,
        F::D16_UNORM
            | F::X8_D24_UNORM_PACK32
            | F::D32_SFLOAT
            | F::S8_UINT
            | F::D16_UNORM_S8_UINT
            | F::D24_UNORM_S8_UINT
            | F::D32_SFLOAT_S8_UINT
    )
}

/// The format of a view of DXGI format `dxgi` of an image made with format `image`. A view of a
/// depth image reads its depth (`R32_FLOAT`, `R24_UNORM_X8_TYPELESS`, `R16_UNORM`...) or its
/// stencil (`X24_TYPELESS_G8_UINT`, `X32_TYPELESS_G8X24_UINT`), and a depth-stencil view
/// (`D24_UNORM_S8_UINT`...) both.
pub fn view(dxgi: u32, image: vk::Format) -> Option<ViewFormat> {
    use vk::ComponentSwizzle as S;
    use vk::ImageAspectFlags as A;
    if is_depth(image) {
        let depth_and_stencil = crate::list::aspects(image);
        let aspect = match dxgi {
            // the depth-stencil views
            20 | 40 | 45 | 55 => depth_and_stencil,
            22 | 47 => A::STENCIL,
            _ => A::DEPTH,
        };
        return Some(ViewFormat {
            format: image,
            aspect,
            // A stencil view reads its value in green (D3D12's `G8`).
            swizzle: if aspect == A::STENCIL {
                vk::ComponentMapping {
                    r: S::ZERO,
                    g: S::R,
                    b: S::ZERO,
                    a: S::ONE,
                }
            } else {
                IDENTITY
            },
        });
    }
    let format = resource(dxgi)?;
    let swizzle = match dxgi {
        // B8G8R8X8: alpha reads one
        88 | 92 | 93 => vk::ComponentMapping {
            a: S::ONE,
            ..IDENTITY
        },
        // A8_UNORM: the one channel is alpha
        65 => vk::ComponentMapping {
            r: S::ZERO,
            g: S::ZERO,
            b: S::ZERO,
            a: S::R,
        },
        _ => IDENTITY,
    };
    Some(ViewFormat {
        format,
        aspect: A::COLOR,
        swizzle,
    })
}

/// Bytes per texel (per block of a compressed format) and the block's width in texels (1, or 4
/// for block-compressed formats), of one aspect of `f`: depth reads as its stored bytes, a
/// copy's stencil as one byte.
pub fn texel(f: vk::Format, aspect: vk::ImageAspectFlags) -> Option<(u32, u32)> {
    use vk::Format as F;
    if aspect == vk::ImageAspectFlags::STENCIL {
        return Some((1, 1));
    }
    Some(match f {
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => (16, 1),
        F::R32G32B32_UINT | F::R32G32B32_SINT | F::R32G32B32_SFLOAT => (12, 1),
        F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_SINT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R32G32_SFLOAT => (8, 1),
        F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_SINT
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::R16G16_SFLOAT
        | F::R16G16_UNORM
        | F::R16G16_UINT
        | F::R16G16_SNORM
        | F::R16G16_SINT
        | F::R32_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::D32_SFLOAT
        | F::D32_SFLOAT_S8_UINT
        | F::D24_UNORM_S8_UINT
        | F::X8_D24_UNORM_PACK32 => (4, 1),
        F::R8G8_UNORM
        | F::R8G8_UINT
        | F::R8G8_SNORM
        | F::R8G8_SINT
        | F::R16_SFLOAT
        | F::R16_UNORM
        | F::R16_UINT
        | F::R16_SNORM
        | F::R16_SINT
        | F::D16_UNORM
        | F::R5G6B5_UNORM_PACK16
        | F::A1R5G5B5_UNORM_PACK16
        | F::A4R4G4B4_UNORM_PACK16
        | F::R4G4B4A4_UNORM_PACK16 => (2, 1),
        F::R8_UNORM | F::R8_UINT | F::R8_SNORM | F::R8_SINT | F::S8_UINT => (1, 1),
        F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK => (8, 4),
        F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => (16, 4),
        _ => return None,
    })
}

/// Whether `f` holds integers (render targets of it cannot blend).
pub fn is_integer(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        f,
        F::R32G32B32A32_UINT
            | F::R32G32B32A32_SINT
            | F::R32G32B32_UINT
            | F::R32G32B32_SINT
            | F::R16G16B16A16_UINT
            | F::R16G16B16A16_SINT
            | F::R32G32_UINT
            | F::R32G32_SINT
            | F::A2B10G10R10_UINT_PACK32
            | F::R8G8B8A8_UINT
            | F::R8G8B8A8_SINT
            | F::R16G16_UINT
            | F::R16G16_SINT
            | F::R32_UINT
            | F::R32_SINT
            | F::R8G8_UINT
            | F::R8G8_SINT
            | F::R16_UINT
            | F::R16_SINT
            | F::R8_UINT
            | F::R8_SINT
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_format_has_a_texel_size() {
        for dxgi in 1..=191 {
            if let Some(f) = resource(dxgi) {
                assert!(
                    texel(f, crate::list::aspects(f) & !vk::ImageAspectFlags::STENCIL).is_some()
                        || is_depth(f),
                    "DXGI {dxgi} as {f:?}"
                );
            }
        }
    }

    #[test]
    fn views_of_depth_read_one_aspect() {
        let d = vk::Format::D24_UNORM_S8_UINT;
        assert_eq!(view(46, d).unwrap().aspect, vk::ImageAspectFlags::DEPTH);
        assert_eq!(view(47, d).unwrap().aspect, vk::ImageAspectFlags::STENCIL);
        assert_eq!(
            view(45, d).unwrap().aspect,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        );
        assert_eq!(
            view(41, vk::Format::D32_SFLOAT).unwrap().format,
            vk::Format::D32_SFLOAT
        );
        assert_eq!(
            view(41, vk::Format::R32_SFLOAT).unwrap().format,
            vk::Format::R32_SFLOAT
        );
    }
}
