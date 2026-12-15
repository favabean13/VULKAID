//! Raw views of typed buffer views, for programs that read or write a typed
//! buffer view raw.
//!
//! The console reads any buffer descriptor raw (words at byte offsets:
//! `buffer_load_dword`, `buffer_atomic_add`), whatever format it names, and
//! the title does: a pass clears and reads its counts through typed views
//! of a buffer and adds them up through raw ones of the same slots. A host
//! descriptor of a typed buffer view is a texel buffer's, which a program's
//! raw buffer does not read as one: its reads and writes land nowhere.
//! So where a program reads an entry raw (`larp_shader::emit::HostShader::
//! raw_views`, `SLOT_SLOTS_RAW`) and the view there is typed, it is shown
//! the raw view of the same bytes made here ([`of`]): by `crate::draw` in a
//! single slot of the stage's list, by the view heap in a twin host slot
//! of the title slot (`crate::descriptor::host`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::descriptor::View;

/// D3D12's buffer dimension, in a view description's second word and in a
/// resource description's first.
const BUFFER: u32 = 1;
/// `DXGI_FORMAT_R32_TYPELESS`, a raw view's format.
const R32_TYPELESS: u32 = 39;
/// `D3D12_BUFFER_SRV_FLAG_RAW` and `D3D12_BUFFER_UAV_FLAG_RAW`.
const RAW: u32 = 1;

/// The raw view of the bytes the typed buffer view `view` shows; `None` for
/// every other view (a raw or structured one is read raw as it is).
///
/// A view description is the host's layout: a shader view's first element
/// at words 4 and 5, its count at 6, stride 7, flags 8; an unordered access
/// view's at 2 and 3, 4, 5 and 8. The raw view begins at the 4 bytes at or
/// below the typed view's first byte and ends at the 4 at or past its end.
pub(crate) fn of(view: &View) -> Option<View> {
    let mut twin = view.clone();
    let (desc, unordered): (&mut [u32], bool) = match &mut twin {
        View::Shader(_, Some(d)) => (&mut d[..], false),
        View::Unordered(_, _, Some(d)) => (&mut d[..], true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => (&mut d[..10], *unordered),
        _ => return None,
    };
    if desc[1] != BUFFER || desc[0] == 0 || desc[0] == R32_TYPELESS {
        return None;
    }
    let bytes = crate::resource::element(crate::resource::pc_format(desc[0]))?.0;
    let (first_at, count_at, stride_at, flags_at) = if unordered {
        (2, 4, 5, 8)
    } else {
        (4, 6, 7, 8)
    };
    let first = u64::from(desc[first_at]) | u64::from(desc[first_at + 1]) << 32;
    let start = first.checked_mul(bytes)?;
    let end = start.checked_add(u64::from(desc[count_at]).checked_mul(bytes)?)?;
    if start % 4 != 0 {
        UNALIGNED.fetch_add(1, Relaxed);
    }
    let first = start / 4;
    let count = u32::try_from(end.div_ceil(4) - first).ok()?;
    desc[0] = R32_TYPELESS;
    desc[first_at] = first as u32;
    desc[first_at + 1] = (first >> 32) as u32;
    desc[count_at] = count;
    desc[stride_at] = 0;
    desc[flags_at] = RAW;
    Some(twin)
}

/// Typed views whose raw twin begins up to 3 bytes before them (an element
/// of 1 or 2 bytes not on 4): the program's byte offsets then fall that
/// far short.
static UNALIGNED: AtomicU64 = AtomicU64::new(0);

/// Counts: raw twins shown to a stage's table entries, made in the view
/// heap's twin slots, given back, and refused for want of a host slot.
pub(crate) static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) const TABLE: usize = 0;
pub(crate) const HEAP: usize = 1;
pub(crate) const GIVEN_BACK: usize = 2;
pub(crate) const NO_SLOT: usize = 3;

pub(crate) fn add(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Relaxed);
}

/// The counts since the start, for the periodic report.
#[cfg(feature = "diagnostics")]
pub(crate) fn line() {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    tracing::debug!(
        "raw twins of typed buffer views since the start: shown to stages' table entries {}, made in the view heap's \
         twin slots {}, given back {}, refused for want of a host slot {}; typed views not on 4 bytes {}",
        c(TABLE),
        c(HEAP),
        c(GIVEN_BACK),
        c(NO_SLOT),
        UNALIGNED.load(Relaxed)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typed_uav_becomes_raw_in_words() {
        // R32_UINT (42), buffer, first element 8, 256 elements.
        let mut d = [0u32; 10];
        d[0] = 42;
        d[1] = BUFFER;
        d[2] = 8;
        d[4] = 256;
        let View::Unordered(_, _, Some(t)) = of(&View::Unordered(1, 0, Some(d))).unwrap() else {
            panic!()
        };
        assert_eq!(
            (t[0], t[2], t[3], t[4], t[5], t[8]),
            (R32_TYPELESS, 8, 0, 256, 0, RAW)
        );
    }

    #[test]
    fn a_typed_srv_of_two_byte_elements_rounds_out() {
        // R16_UINT (57), first element 3 (byte 6), 5 elements (to byte 16).
        let mut d = [0u32; 10];
        d[0] = 57;
        d[1] = BUFFER;
        d[4] = 3;
        d[6] = 5;
        let View::Shader(_, Some(t)) = of(&View::Shader(1, Some(d))).unwrap() else {
            panic!()
        };
        assert_eq!((t[4], t[6], t[8]), (1, 3, RAW));
    }

    #[test]
    fn raw_structured_and_textures_have_none() {
        let mut d = [0u32; 10];
        d[1] = BUFFER;
        d[0] = R32_TYPELESS;
        assert!(of(&View::Shader(1, Some(d))).is_none());
        d[0] = 0;
        assert!(of(&View::Shader(1, Some(d))).is_none());
        d[0] = 28;
        d[1] = 4;
        assert!(of(&View::Shader(1, Some(d))).is_none());
    }
}
