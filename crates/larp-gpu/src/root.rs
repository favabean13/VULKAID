//! Root signatures.
//!
//! The title's descriptions are laid out as on PC; they are serialized as
//! D3D12 serializes them (larp-vk's `RTS0`), into a blob object whose two
//! methods sit in the console's slots, and read back the same way. The
//! console's own flags (bit 24 and up) are dropped first.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::d3d12::{
    D3D_ROOT_SIGNATURE_VERSION, D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAGS,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0,
};

use crate::object::{
    self, BLOB, DESERIALIZER, E_INVALIDARG, E_POINTER, HRESULT, Iid, Object, ROOT_SIGNATURE, Table,
    This, guid,
};
use crate::resource::PAGEABLE_IIDS;

const ROOT_SIGNATURE_IIDS: [Iid; 3] = [
    guid(
        0xc54a6b66,
        0x72df,
        0x4ee8,
        [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const UNKNOWN: Iid = guid(
    0x00000000,
    0x0000,
    0x0000,
    [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);

/// `ID3DBlob` (`ID3D10Blob`).
const BLOB_IIDS: [Iid; 2] = [
    guid(
        0x8ba5fb08,
        0x5195,
        0x40e2,
        [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
    ),
    UNKNOWN,
];

/// `ID3D12RootSignatureDeserializer`.
const DESERIALIZER_IIDS: [Iid; 2] = [
    guid(
        0x34ab647b,
        0x3cc8,
        0x46ac,
        [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46],
    ),
    UNKNOWN,
];

const CONSOLE_FLAGS: i32 = 0xff00_0000_u32 as i32;

/// A description serialized, into a new blob in `blob`; no error blob.
///
/// # Safety
/// `desc`'s arrays are as long as it says.
unsafe fn serialized(
    mut desc: D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    blob: *mut This,
    error: *mut *mut c_void,
) -> HRESULT {
    if blob.is_null() {
        return E_POINTER;
    }
    if !error.is_null() {
        // SAFETY: the title passes room for a pointer.
        unsafe { error.write(std::ptr::null_mut()) };
    }
    // SAFETY: every version's description starts with the same fields.
    let flags = unsafe { &mut desc.Anonymous.Desc_1_0.Flags };
    if flags.0 & CONSOLE_FLAGS != 0 {
        tracing::debug!(
            flags = format_args!("{:#x}", flags.0),
            "root signature: the console's flags dropped"
        );
        *flags = D3D12_ROOT_SIGNATURE_FLAGS(flags.0 & !CONSOLE_FLAGS);
    }
    // SAFETY: the caller's.
    match unsafe { crate::d3d12::root::from_versioned(&desc) } {
        Ok(desc) => {
            let blob_object = Box::new(Blob {
                object: Object::new(&BLOB_FUNCTIONS),
                bytes: desc.serialize(),
            });
            object::hand_out(BLOB, blob_object, &BLOB_IIDS[0], &BLOB_IIDS, blob)
        }
        Err(e) => {
            tracing::warn!(%e, "root signature: not serialized");
            // SAFETY: checked non-null.
            unsafe { blob.write(std::ptr::null()) };
            E_INVALIDARG
        }
    }
}

/// `d3d12_xs!D3D12SerializeRootSignature`.
pub extern "system" fn serialize(
    desc: *const D3D12_ROOT_SIGNATURE_DESC,
    _version: u32,
    blob: *mut This,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION(1),
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_0: desc },
    };
    // SAFETY: the title's arrays.
    unsafe { serialized(desc, blob, error) }
}

/// `d3d12_xs!D3D12SerializeVersionedRootSignature`.
pub extern "system" fn serialize_versioned(
    desc: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    blob: *mut This,
    error: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    // SAFETY: the title's arrays.
    unsafe { serialized(desc, blob, error) }
}

/// A serialized root signature (`ID3DBlob`).
#[repr(C)]
struct Blob {
    object: Object,
    bytes: Vec<u8>,
}

extern "system" fn blob_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &BLOB_IIDS).then_some(this);
    object::answer(BLOB, iid, found, out)
}
extern "system" fn blob_release(this: This) -> u32 {
    object::release_boxed::<Blob>(this)
}
extern "system" fn blob_pointer(this: This) -> *const u8 {
    // SAFETY: `this` is a `Blob`.
    unsafe { &*this.cast::<Blob>() }.bytes.as_ptr()
}
extern "system" fn blob_size(this: This) -> usize {
    // SAFETY: `this` is a `Blob`.
    unsafe { &*this.cast::<Blob>() }.bytes.len()
}

static BLOB_FUNCTIONS: Table<5> = Table([
    blob_query as *const (),
    object::add_ref as *const (),
    blob_release as *const (),
    blob_pointer as *const (),
    blob_size as *const (),
]);

/// A serialized root signature read back (`ID3D12RootSignatureDeserializer`).
#[repr(C)]
struct Deserializer {
    object: Object,
    read: crate::d3d12::root::Deserialized,
}

/// `d3d12_xs!D3D12CreateRootSignatureDeserializer`. The title's upscaler
/// asks with the PC interface id.
pub extern "system" fn create_deserializer(
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
    match crate::d3d12::root::deserialize_root_signature(bytes) {
        Ok(read) => {
            let made = Box::new(Deserializer {
                object: Object::new(&DESERIALIZER_FUNCTIONS),
                read,
            });
            object::hand_out(DESERIALIZER, made, iid, &DESERIALIZER_IIDS, out)
        }
        Err(e) => {
            tracing::warn!(%e, "root signature: not read back");
            // SAFETY: checked non-null.
            unsafe { out.write(std::ptr::null()) };
            E_INVALIDARG
        }
    }
}

extern "system" fn deserializer_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &DESERIALIZER_IIDS).then_some(this);
    object::answer(DESERIALIZER, iid, found, out)
}
extern "system" fn deserializer_release(this: This) -> u32 {
    object::release_boxed::<Deserializer>(this)
}
extern "system" fn deserializer_desc(this: This) -> *const D3D12_ROOT_SIGNATURE_DESC {
    // SAFETY: `this` is a `Deserializer`.
    &unsafe { &*this.cast::<Deserializer>() }.read.desc
}

static DESERIALIZER_FUNCTIONS: Table<4> = Table([
    deserializer_query as *const (),
    object::add_ref as *const (),
    deserializer_release as *const (),
    deserializer_desc as *const (),
]);

#[repr(C)]
struct RootSignature {
    object: Object,
    /// The serialized form, kept for translating pipelines later.
    blob: Vec<u8>,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if blob.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes `size` bytes.
    let blob = unsafe { std::slice::from_raw_parts(blob, size) }.to_vec();
    tracing::debug!(size, "root signature: created");
    let root = Box::new(RootSignature {
        object: Object::new(&FUNCTIONS),
        blob,
    });
    object::hand_out(ROOT_SIGNATURE, root, iid, &ROOT_SIGNATURE_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ROOT_SIGNATURE_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<RootSignature>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ROOT_SIGNATURE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};
