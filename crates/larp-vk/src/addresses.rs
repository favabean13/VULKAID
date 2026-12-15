//! With breadcrumbs on: which object held a faulting address. `VK_EXT_device_address_binding_report`
//! tells, through the debug messenger, each range of the card's addresses bound to an object
//! (its memory, a buffer or an image) and each range unbound; [`owner`] names, for an address of
//! a fault report, the object bound there now, those bound there before (and how long ago they
//! went), and the nearest live ranges about it (a write past an object's end).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

use ash::vk;

/// Unbound ranges kept for a fault report.
const GONE: usize = 1 << 16;

struct Range {
    size: u64,
    what: String,
    at: Instant,
}

#[derive(Default)]
struct Book {
    live: BTreeMap<u64, Range>,
    gone: VecDeque<(u64, Range, Instant)>,
    /// What the creator said of an object, by raw handle ([`describe`]).
    described: HashMap<u64, String>,
}

static BOOK: Mutex<Option<Book>> = Mutex::new(None);

/// GPU addresses compared without the sign extension of bit 47 (fault reports give either).
fn plain(address: u64) -> u64 {
    address & 0x0000_ffff_ffff_ffff
}

/// The book is kept from now on (the messenger is made).
pub(crate) fn start() {
    BOOK.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Book::default);
}

/// Whether ranges are told (breadcrumbs on, the extension there).
pub(crate) fn on() -> bool {
    BOOK.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

/// What the object of raw handle `handle` is, for [`owner`]'s lines (kept while the book is).
pub(crate) fn describe(handle: u64, what: impl FnOnce() -> String) {
    if let Some(book) = BOOK.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        book.described.insert(handle, what());
    }
}

/// What [`describe`] was told of the object of raw handle `handle`.
pub(crate) fn told(handle: u64) -> Option<String> {
    BOOK.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|b| b.described.get(&handle).cloned())
}

/// The debug messenger's callback for `DEVICE_ADDRESS_BINDING` messages.
pub(crate) unsafe extern "system" fn report(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if !kind.contains(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING) {
        return vk::FALSE;
    }
    let Some(data) = (unsafe { data.as_ref() }) else {
        return vk::FALSE;
    };
    // (the binding's data is in the callback data's chain)
    let mut next = data.p_next as *const vk::BaseInStructure<'_>;
    let mut binding = None;
    while let Some(s) = unsafe { next.as_ref() } {
        if s.s_type == vk::StructureType::DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT {
            binding =
                Some(unsafe { &*(next as *const vk::DeviceAddressBindingCallbackDataEXT<'_>) });
            break;
        }
        next = s.p_next;
    }
    let Some(b) = binding else {
        return vk::FALSE;
    };
    let objects: &[vk::DebugUtilsObjectNameInfoEXT<'_>] =
        if data.object_count == 0 || data.p_objects.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(data.p_objects, data.object_count as usize) }
        };
    let mut guard = BOOK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(book) = guard.as_mut() else {
        return vk::FALSE;
    };
    let what = objects
        .first()
        .map(|o| {
            let name = unsafe { o.object_name_as_c_str() }
                .map(|n| n.to_string_lossy().into_owned())
                .filter(|n| !n.is_empty());
            let told = book.described.get(&o.object_handle);
            format!(
                "{:?} {:#x}{}{}{}",
                o.object_type,
                o.object_handle,
                name.map(|n| format!(" \"{n}\"")).unwrap_or_default(),
                told.map(|t| format!(" ({t})")).unwrap_or_default(),
                if b.flags
                    .contains(vk::DeviceAddressBindingFlagsEXT::INTERNAL_OBJECT)
                {
                    " (the driver's own)"
                } else {
                    ""
                },
            )
        })
        .unwrap_or_else(|| "an object not named".into());
    let base = plain(b.base_address);
    let now = Instant::now();
    if b.binding_type == vk::DeviceAddressBindingTypeEXT::BIND {
        book.live.insert(
            base,
            Range {
                size: b.size,
                what,
                at: now,
            },
        );
    } else {
        let range = book.live.remove(&base).unwrap_or(Range {
            size: b.size,
            what,
            at: now,
        });
        if let Some(o) = objects.first() {
            book.described.remove(&o.object_handle);
        }
        if book.gone.len() == GONE {
            book.gone.pop_front();
        }
        book.gone.push_back((base, range, now));
    }
    vk::FALSE
}

/// What held `address` (a fault report's), as text: empty when the book is not kept.
pub(crate) fn owner(address: u64) -> String {
    let guard = BOOK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(book) = guard.as_ref().filter(|b| !b.live.is_empty()) else {
        return String::new();
    };
    let a = plain(address);
    let mut text = at(book, a);
    if a & 1 << 47 != 0 {
        text.push_str(&format!(
            " [without bit 47, {:#x}:{}",
            a & !(1 << 47),
            &at(book, a & !(1 << 47))[1..]
        ));
    }
    text
}

/// [`owner`] of the plain address `a`.
fn at(book: &Book, a: u64) -> String {
    let now = Instant::now();
    let ago = |t: Instant| now.duration_since(t).as_secs_f64() * 1e3;
    let mut parts = Vec::new();
    let mut below = book.live.range(..=a).rev();
    match below.next() {
        Some((&base, r)) if a < base + r.size => parts.push(format!(
            "bound now to {} at {base:#x}+{:#x} (offset {:#x}), bound {:.0} ms before",
            r.what,
            r.size,
            a - base,
            ago(r.at)
        )),
        Some((&base, r)) => parts.push(format!(
            "nothing bound there now; {:#x} bytes past the end of {} at {base:#x}+{:#x}",
            a - (base + r.size),
            r.what,
            r.size
        )),
        None => parts.push("nothing bound there now, nor below it".into()),
    }
    if let Some((&base, r)) = book.live.range(a + 1..).next() {
        parts.push(format!(
            "{:#x} bytes before {} at {base:#x}+{:#x}",
            base - a,
            r.what,
            r.size
        ));
    }
    let mut before = 0;
    for (base, r, gone) in book.gone.iter().rev() {
        if (*base..base + r.size).contains(&a) {
            parts.push(format!(
                "once {} at {base:#x}+{:#x} (offset {:#x}), unbound {:.0} ms before after {:.0} ms bound",
                r.what,
                r.size,
                a - base,
                ago(*gone),
                gone.duration_since(r.at).as_secs_f64() * 1e3
            ));
            before += 1;
            if before == 3 {
                break;
            }
        }
    }
    format!(
        " [{}; {} ranges bound, {} unbound ones kept]",
        parts.join("; "),
        book.live.len(),
        book.gone.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tell(base: u64, size: u64, handle: u64, bind: bool) {
        let mut binding = vk::DeviceAddressBindingCallbackDataEXT::default()
            .base_address(base)
            .size(size)
            .binding_type(if bind {
                vk::DeviceAddressBindingTypeEXT::BIND
            } else {
                vk::DeviceAddressBindingTypeEXT::UNBIND
            });
        let objects = [vk::DebugUtilsObjectNameInfoEXT {
            object_type: vk::ObjectType::IMAGE,
            object_handle: handle,
            ..Default::default()
        }];
        let data = vk::DebugUtilsMessengerCallbackDataEXT::default()
            .objects(&objects)
            .push_next(&mut binding);
        unsafe {
            report(
                vk::DebugUtilsMessageSeverityFlagsEXT::INFO,
                vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING,
                &data,
                std::ptr::null_mut(),
            )
        };
    }

    #[test]
    fn a_fault_names_the_object_bound_there_and_the_one_gone() {
        start();
        describe(0x11, || "TYPE_3D a 3D image".into());
        tell(0x7_8d60_0000, 0x20_0000, 0x11, true);
        tell(0x7_8d80_0000, 0x10_0000, 0x22, true);
        let inside = owner(0x7_8d70_0000);
        assert!(
            inside.contains("bound now to IMAGE 0x11 (TYPE_3D a 3D image)"),
            "{inside}"
        );
        assert!(inside.contains("offset 0x100000"), "{inside}");
        // (a fault report's sign-extended address is the binding's plain one)
        tell(0x8001_0000_0000, 0x1000, 0x33, true);
        let high = owner(0xffff_8001_0000_0800);
        assert!(high.contains("bound now to IMAGE 0x33"), "{high}");
        tell(0x7_8d60_0000, 0x20_0000, 0x11, false);
        let gone = owner(0x7_8d7f_f000);
        assert!(gone.contains("nothing bound there now"), "{gone}");
        assert!(gone.contains("0x1000 bytes before IMAGE 0x22"), "{gone}");
        assert!(
            gone.contains("once IMAGE 0x11 (TYPE_3D a 3D image) at 0x78d600000+0x200000"),
            "{gone}"
        );
    }
}
