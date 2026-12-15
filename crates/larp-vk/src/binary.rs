//! Pipelines kept as `VK_KHR_pipeline_binary`'s binaries, by hand: ash 0.38 has no bindings for
//! it. The types and values are those of the Khronos headers (`vulkan_core.h`).
//!
//! A pipeline cache holds every pipeline made into it in the process's memory, and is saved
//! whole: some 240 KB a translated pipeline, so the title's 90,000 would be some 20 GB held. A
//! pipeline's binaries are its own: the caller keeps them where it likes (on disk) and gives
//! them back when the pipeline is made again, and nothing of them stays in memory once it is.
//!
//! [`binaries`] runs a closure that makes one pipeline, with what to do for it: capture its
//! binaries, or make it from binaries given. Both are made with no pipeline cache (the
//! extension's rule). Binaries the driver no longer takes (another driver's) are passed over,
//! and the pipeline is compiled and captured instead.

use std::cell::RefCell;
use std::ffi::{CStr, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;

use crate::device::Device;
use crate::error::{Result, vk_err};

pub(crate) const NAME: &CStr = c"VK_KHR_pipeline_binary";

/// `VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR`.
const KEY_SIZE: usize = 32;

/// `VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR`.
const CAPTURE_DATA: vk::PipelineCreateFlags2KHR = vk::PipelineCreateFlags2KHR::from_raw(1 << 31);

/// `VkStructureType` values.
mod st {
    use ash::vk::StructureType as S;
    pub const PHYSICAL_DEVICE_FEATURES: S = S::from_raw(1_000_483_000);
    pub const CREATE_INFO: S = S::from_raw(1_000_483_001);
    pub const INFO: S = S::from_raw(1_000_483_002);
    pub const KEY: S = S::from_raw(1_000_483_003);
    pub const PIPELINE_CREATE_INFO: S = S::from_raw(1_000_483_007);
    pub const PHYSICAL_DEVICE_PROPERTIES: S = S::from_raw(1_000_483_004);
    pub const RELEASE_CAPTURED_DATA_INFO: S = S::from_raw(1_000_483_005);
    pub const DATA_INFO: S = S::from_raw(1_000_483_006);
    pub const HANDLES_INFO: S = S::from_raw(1_000_483_009);
}

/// `VkPhysicalDevicePipelineBinaryFeaturesKHR`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub pipeline_binaries: vk::Bool32,
}

impl Default for Features {
    fn default() -> Self {
        Self {
            s_type: st::PHYSICAL_DEVICE_FEATURES,
            p_next: null_mut(),
            pipeline_binaries: vk::FALSE,
        }
    }
}

// SAFETY: a structure of the features chain, as the header declares it.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Features {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for Features {}

/// `VkPhysicalDevicePipelineBinaryPropertiesKHR`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Properties {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    internal_cache: vk::Bool32,
    internal_cache_control: vk::Bool32,
    prefers_internal_cache: vk::Bool32,
    precompiled_internal_cache: vk::Bool32,
    compressed_data: vk::Bool32,
}

// SAFETY: a structure of the properties chain, as the header declares it.
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for Properties {}

/// `VkPipelineBinaryKeyKHR`.
#[repr(C)]
struct Key {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    key_size: u32,
    key: [u8; KEY_SIZE],
}

impl Key {
    fn of(bytes: &[u8]) -> Self {
        let mut key = [0; KEY_SIZE];
        let n = bytes.len().min(KEY_SIZE);
        key[..n].copy_from_slice(&bytes[..n]);
        Self {
            s_type: st::KEY,
            p_next: null_mut(),
            key_size: n as u32,
            key,
        }
    }
}

/// `VkPipelineBinaryDataKHR`.
#[repr(C)]
struct Data {
    size: usize,
    data: *mut c_void,
}

/// `VkPipelineBinaryKeysAndDataKHR`.
#[repr(C)]
struct KeysAndData {
    count: u32,
    keys: *const Key,
    data: *const Data,
}

/// `VkPipelineBinaryCreateInfoKHR`.
#[repr(C)]
struct CreateInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    keys_and_data: *const KeysAndData,
    pipeline: vk::Pipeline,
    pipeline_create_info: *const c_void,
}

/// `VkPipelineCreateInfoKHR`: a pipeline's create info, for its key.
#[repr(C)]
struct PipelineInfo {
    s_type: vk::StructureType,
    p_next: *mut c_void,
}

/// `VkPipelineBinaryInfoKHR`, chained to a pipeline's create info.
#[repr(C)]
struct Info {
    s_type: vk::StructureType,
    p_next: *const c_void,
    count: u32,
    binaries: *const u64,
}

/// `VkReleaseCapturedPipelineDataInfoKHR`.
#[repr(C)]
struct ReleaseInfo {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pipeline: vk::Pipeline,
}

/// `VkPipelineBinaryDataInfoKHR`.
#[repr(C)]
struct DataInfo {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    binary: u64,
}

/// `VkPipelineBinaryHandlesInfoKHR`.
#[repr(C)]
struct Handles {
    s_type: vk::StructureType,
    p_next: *const c_void,
    count: u32,
    binaries: *mut u64,
}

type CreateBinaries = unsafe extern "system" fn(
    vk::Device,
    *const CreateInfo,
    *const c_void,
    *mut Handles,
) -> vk::Result;
type GetKey = unsafe extern "system" fn(vk::Device, *const PipelineInfo, *mut Key) -> vk::Result;
type DestroyBinary = unsafe extern "system" fn(vk::Device, u64, *const c_void);
type GetData = unsafe extern "system" fn(
    vk::Device,
    *const DataInfo,
    *mut Key,
    *mut usize,
    *mut c_void,
) -> vk::Result;
type ReleaseData =
    unsafe extern "system" fn(vk::Device, *const ReleaseInfo, *const c_void) -> vk::Result;

/// The extension's functions.
#[derive(Clone, Copy)]
pub(crate) struct Fns {
    create: CreateBinaries,
    key: GetKey,
    destroy: DestroyBinary,
    get_data: GetData,
    release: ReleaseData,
    /// The driver keeps pipelines' code on disk itself and asks for none to be captured
    /// (`pipelineBinaryPrefersInternalCache`).
    internal: bool,
}

impl Fns {
    /// The functions of `device`, or none where any is missing; says what the driver keeps itself.
    pub(crate) fn load(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: vk::Device,
    ) -> Option<Self> {
        let get = |name: &CStr| unsafe {
            (instance.fp_v1_0().get_device_proc_addr)(device, name.as_ptr())
        };
        // SAFETY: each pointer is the driver's function of that name, whose type the header gives.
        let mut fns = unsafe {
            Self {
                create: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<CreateBinaries>>(
                    get(c"vkCreatePipelineBinariesKHR"),
                )?,
                key: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<GetKey>>(get(
                    c"vkGetPipelineKeyKHR",
                ))?,
                destroy: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<DestroyBinary>>(
                    get(c"vkDestroyPipelineBinaryKHR"),
                )?,
                get_data: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<GetData>>(get(
                    c"vkGetPipelineBinaryDataKHR",
                ))?,
                release: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<ReleaseData>>(get(
                    c"vkReleaseCapturedPipelineDataKHR",
                ))?,
                internal: false,
            }
        };
        let mut p = Properties {
            s_type: st::PHYSICAL_DEVICE_PROPERTIES,
            p_next: null_mut(),
            internal_cache: 0,
            internal_cache_control: 0,
            prefers_internal_cache: 0,
            precompiled_internal_cache: 0,
            compressed_data: 0,
        };
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p);
        unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
        fns.internal = p.internal_cache == vk::TRUE && p.prefers_internal_cache == vk::TRUE;
        tracing::info!(
            internal_cache = p.internal_cache == vk::TRUE,
            prefers_internal_cache = p.prefers_internal_cache == vk::TRUE,
            compressed = p.compressed_data == vk::TRUE,
            "pipeline binaries (VK_KHR_pipeline_binary; LARP_VK_BINARIES=1)"
        );
        Some(fns)
    }
}

/// One binary of a pipeline: the driver's key for it, and its data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binary {
    pub key: Vec<u8>,
    pub data: Vec<u8>,
}

/// A pipeline's binaries, and the driver's key for what it was made from (its global key:
/// binaries are given back only to a pipeline of the same).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipelineBinaries {
    pub key: Vec<u8>,
    pub binaries: Vec<Binary>,
}

/// What the pipeline [`binaries`] ran the making of was made from.
#[derive(Debug, Default)]
pub enum Made {
    /// No pipeline made, or the device has no binaries: as without [`binaries`].
    #[default]
    Plain,
    /// Made from the binaries given.
    Loaded,
    /// Compiled with no pipeline cache, where the driver keeps the code on disk itself and
    /// asks that none be captured: made again from the driver's cache.
    Internal,
    /// Compiled; its binaries, to give the next time it is made (none where the driver gave
    /// none).
    Captured(PipelineBinaries),
}

thread_local! {
    /// What the next pipeline made on this thread is made with ([`binaries`]): the binaries to
    /// make it from, or none to capture them.
    static ASKED: RefCell<Option<Option<PipelineBinaries>>> = const { RefCell::new(None) };
    /// What it was made from.
    static MADE: RefCell<Made> = const { RefCell::new(Made::Plain) };
    /// Whether pipelines made on this thread now are made without the device's pipeline cache
    /// ([`uncached`]).
    static UNCACHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `make` with every pipeline made on this thread meanwhile made without the device's
/// pipeline cache: the driver's own cache on disk keeps it, and the device's (held whole in
/// memory and saved) does not grow by it. For pipelines made only so that the driver has
/// compiled them, and released.
pub fn uncached<T>(make: impl FnOnce() -> T) -> T {
    let was = UNCACHED.replace(true);
    let made = make();
    UNCACHED.set(was);
    made
}

/// The pipeline cache pipelines made on this thread now are made with ([`uncached`]).
fn cache_of(device: &Device) -> vk::PipelineCache {
    if UNCACHED.get() {
        vk::PipelineCache::null()
    } else {
        device.pipeline_cache
    }
}

/// Runs `make`, which makes one pipeline of `device` (the first made on this thread meanwhile;
/// any other is made as without this): from `from` if given, else compiled with its binaries
/// captured. Says what the pipeline was made from.
pub fn binaries<T>(
    device: &Device,
    from: Option<PipelineBinaries>,
    make: impl FnOnce() -> T,
) -> (T, Made) {
    if device.binary.is_none() {
        return (make(), Made::Plain);
    }
    ASKED.set(Some(from));
    MADE.set(Made::Plain);
    let made = make();
    ASKED.set(None);
    (made, MADE.take())
}

/// Makes a pipeline by `create`, given the pipeline cache to make it with and the head of its
/// create info's chain: `flags` (a `VkPipelineCreateFlags2CreateInfoKHR`, where any) in front
/// of `rest`. Under [`binaries`], with no cache, from the binaries asked for (if `key_of`, the
/// driver's key of the create info with that chain, is theirs) or capturing them.
pub(crate) fn make(
    device: &Device,
    flags: vk::PipelineCreateFlags2KHR,
    rest: *const c_void,
    call: &'static str,
    create: impl Fn(vk::PipelineCache, *const c_void) -> std::result::Result<vk::Pipeline, vk::Result>,
    key_of: impl Fn(*const c_void, &dyn Fn(*mut c_void) -> Option<Vec<u8>>) -> Option<Vec<u8>>,
) -> Result<vk::Pipeline> {
    let err = vk_err(call);
    let chained = |flags: vk::PipelineCreateFlags2KHR, rest: *const c_void| {
        let mut f = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(flags);
        f.p_next = rest;
        f
    };
    let asked = ASKED.take();
    let (Some(fns), Some(from)) = (device.binary, asked) else {
        if flags.is_empty() {
            return create(cache_of(device), rest).map_err(err);
        }
        let f = chained(flags, rest);
        return create(cache_of(device), (&raw const f).cast()).map_err(err);
    };
    let raw = device.raw.handle();
    let plain = |cache| {
        if flags.is_empty() {
            return create(cache, rest);
        }
        let f = chained(flags, rest);
        create(cache, (&raw const f).cast())
    };
    if fns.internal {
        let p = plain(vk::PipelineCache::null()).map_err(err)?;
        MADE.set(Made::Internal);
        return Ok(p);
    }
    // The global key of the create info as asked for, its binaries aside (09603).
    let key = {
        let f = chained(flags, rest);
        let head: *const c_void = if flags.is_empty() {
            rest
        } else {
            (&raw const f).cast()
        };
        key_of(head, &|info| {
            let pipeline = PipelineInfo {
                s_type: st::PIPELINE_CREATE_INFO,
                p_next: info,
            };
            let mut key = Key::of(&[]);
            let r = unsafe { (fns.key)(raw, &pipeline, &mut key) };
            (r == vk::Result::SUCCESS)
                .then(|| key.key[..(key.key_size as usize).min(KEY_SIZE)].to_vec())
        })
    };
    if let Some(kept) = from {
        let same = key.as_ref().is_some_and(|k| *k == kept.key);
        if let Some(handles) = same.then(|| load(raw, &fns, &kept.binaries)).flatten() {
            let f = chained(flags, rest);
            let head: *const c_void = if flags.is_empty() {
                rest
            } else {
                (&raw const f).cast()
            };
            let info = Info {
                s_type: st::INFO,
                p_next: head,
                count: handles.len() as u32,
                binaries: handles.as_ptr(),
            };
            let made = create(vk::PipelineCache::null(), (&raw const info).cast());
            for &h in &handles {
                unsafe { (fns.destroy)(raw, h, null()) };
            }
            if let Ok(p) = made {
                MADE.set(Made::Loaded);
                return Ok(p);
            }
        }
        warn_once(
            &TAKEN,
            "pipeline binaries: some given were not taken by the driver; those pipelines are compiled again",
        );
    }
    let f = chained(flags | CAPTURE_DATA, rest);
    let p = match create(vk::PipelineCache::null(), (&raw const f).cast()) {
        Ok(p) => p,
        Err(e @ vk::Result::ERROR_DEVICE_LOST) => return Err(err(e)),
        Err(_) => {
            warn_once(
                &UNCAPTURED,
                "pipeline binaries: a pipeline not made with its data captured is made without",
            );
            return plain(cache_of(device)).map_err(err);
        }
    };
    let captured = capture(raw, &fns, p);
    let release = ReleaseInfo {
        s_type: st::RELEASE_CAPTURED_DATA_INFO,
        p_next: null_mut(),
        pipeline: p,
    };
    // (what it returns is success or out of memory: the pipeline is made either way)
    let _ = unsafe { (fns.release)(raw, &release, null()) };
    // (without a key, binaries kept are never given back: none are kept)
    let binaries = key.as_ref().and(captured).unwrap_or_default();
    MADE.set(Made::Captured(PipelineBinaries {
        key: key.unwrap_or_default(),
        binaries,
    }));
    Ok(p)
}

/// Said once each: binaries not taken, none made, no data, no capture.
static TAKEN: AtomicBool = AtomicBool::new(false);
static NONE: AtomicBool = AtomicBool::new(false);
static NO_DATA: AtomicBool = AtomicBool::new(false);
static UNCAPTURED: AtomicBool = AtomicBool::new(false);

fn warn_once(said: &AtomicBool, what: &str) {
    if !said.swap(true, Ordering::Relaxed) {
        tracing::warn!("{what}");
    }
}

/// The binaries made from `bins`, or none if the driver takes not all of them.
fn load(device: vk::Device, fns: &Fns, bins: &[Binary]) -> Option<Vec<u64>> {
    if bins.is_empty() {
        return None;
    }
    let keys: Vec<Key> = bins.iter().map(|b| Key::of(&b.key)).collect();
    let data: Vec<Data> = bins
        .iter()
        .map(|b| Data {
            size: b.data.len(),
            data: b.data.as_ptr().cast_mut().cast(),
        })
        .collect();
    let kd = KeysAndData {
        count: bins.len() as u32,
        keys: keys.as_ptr(),
        data: data.as_ptr(),
    };
    let info = CreateInfo {
        s_type: st::CREATE_INFO,
        p_next: null(),
        keys_and_data: &kd,
        pipeline: vk::Pipeline::null(),
        pipeline_create_info: null(),
    };
    let mut handles = vec![0u64; bins.len()];
    let mut out = Handles {
        s_type: st::HANDLES_INFO,
        p_next: null(),
        count: bins.len() as u32,
        binaries: handles.as_mut_ptr(),
    };
    let r = unsafe { (fns.create)(device, &info, null(), &mut out) };
    handles.truncate(out.count as usize);
    if r == vk::Result::SUCCESS && handles.len() == bins.len() && handles.iter().all(|&h| h != 0) {
        return Some(handles);
    }
    for h in handles.into_iter().filter(|&h| h != 0) {
        unsafe { (fns.destroy)(device, h, null()) };
    }
    None
}

/// The binaries of `pipeline`, made with its data captured.
fn capture(device: vk::Device, fns: &Fns, pipeline: vk::Pipeline) -> Option<Vec<Binary>> {
    let info = CreateInfo {
        s_type: st::CREATE_INFO,
        p_next: null(),
        keys_and_data: null(),
        pipeline,
        pipeline_create_info: null(),
    };
    let mut out = Handles {
        s_type: st::HANDLES_INFO,
        p_next: null(),
        count: 0,
        binaries: null_mut(),
    };
    if unsafe { (fns.create)(device, &info, null(), &mut out) } != vk::Result::SUCCESS
        || out.count == 0
    {
        warn_once(
            &NONE,
            "pipeline binaries: the driver made none of a pipeline's; such pipelines are compiled at every start",
        );
        return None;
    }
    let mut handles = vec![0u64; out.count as usize];
    out.binaries = handles.as_mut_ptr();
    let made = unsafe { (fns.create)(device, &info, null(), &mut out) };
    handles.truncate(out.count as usize);
    let bins = (made == vk::Result::SUCCESS)
        .then(|| {
            handles
                .iter()
                .map(|&h| data(device, fns, h))
                .collect::<Option<Vec<_>>>()
        })
        .flatten();
    for h in handles.into_iter().filter(|&h| h != 0) {
        unsafe { (fns.destroy)(device, h, null()) };
    }
    if bins.is_none() {
        warn_once(
            &NO_DATA,
            "pipeline binaries: the driver gave no data for one; such pipelines are compiled at every start",
        );
    }
    bins
}

/// The key and data of `binary`.
fn data(device: vk::Device, fns: &Fns, binary: u64) -> Option<Binary> {
    let info = DataInfo {
        s_type: st::DATA_INFO,
        p_next: null_mut(),
        binary,
    };
    let mut key = Key::of(&[]);
    let mut size = 0usize;
    if unsafe { (fns.get_data)(device, &info, &mut key, &mut size, null_mut()) }
        != vk::Result::SUCCESS
    {
        return None;
    }
    let mut data = vec![0u8; size];
    if unsafe { (fns.get_data)(device, &info, &mut key, &mut size, data.as_mut_ptr().cast()) }
        != vk::Result::SUCCESS
    {
        return None;
    }
    data.truncate(size);
    let n = (key.key_size as usize).min(KEY_SIZE);
    Some(Binary {
        key: key.key[..n].to_vec(),
        data,
    })
}
