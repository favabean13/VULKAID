//! Skodar: NVIDIA DLSS frame generation through NVIDIA Streamline, as its
//! own frame generator beside the layer's others ([`crate::dlssfg`]), after
//! the way Darner (a fork of the same base, GPL-3.0) drives it. Ported from
//! the larp-framegen build; also what `LARP_FG_BACKEND=streamline` asks for
//! (1.2.2's own Streamline backend, which this one replaced).
//!
//! The difference to the layer's own DLSS frame generation is who shows the
//! frames: here Streamline's swap chain does, at the driver's pace (with the
//! Reflex markers it needs), instead of the layer's pacer. Everything else
//! stays the layer's: the upscaler (DLSS through NGX, or FSR) gives the
//! frame's depth and motion vectors, whose copies [`crate::dlssfg`] already
//! makes, and the host presents as it always does, through the swap chain
//! calls of Streamline's interposer.
//!
//! Chosen at the start (`frame_generator = skodar` in the settings, or
//! `LARP_FRAME_GENERATOR=skodar`): Streamline has to be in before the
//! host device is made, which then loads Vulkan from Streamline's interposer
//! (`larp_d3d::use_loader`): its `vkCreateDevice` adds the extensions, features
//! and queues its features need, and its swap chain and present calls are
//! the ones the host's swap chain makes and presents with. With anything
//! missing (the folder, a signature, the feature on this card, a device
//! through the interposer) the layer runs as it does without it, with a line
//! in the log that says why. The folder is `LARP_SKODAR_PATH`, else `LARP_STREAMLINE_PATH`,
//! else `LARP_STREAMLINE_DIR`, else `streamline` beside the program:
//! `sl.interposer.dll`, `sl.common.dll`, `sl.dlss_g.dll`, `sl.reflex.dll`,
//! `sl.pcl.dll` and `nvngx_dlssg.dll`, NVIDIA's own files. `LARP_DLSS_PATH`
//! is Streamline's second plugin folder, so that NGX, which Streamline sets
//! up with its plugin folders as model folders, still finds DLSS's model.
//!
//! Streamline is used with manual hooking (Streamline's guide for Vulkan): the
//! system's Vulkan loader stays for everything else (DXGI's adapter list), and
//! command buffers are not tracked by it.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use larp_d3d::{CreateDXGIFactory1, IDXGIFactory1};
use larp_vk::vk::{self, Handle};

const INTERPOSER: &str = "sl.interposer.dll";
/// NGX's project id: the one [`crate::dlss`] gives NGX, so that both of the
/// process's starts of NGX name the same project.
const PROJECT_ID: &CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
const ENGINE_VERSION: &CStr = c"1.0";
/// Frame generation's viewport.
const VIEWPORT: u32 = 0;

/// Skodar is the frame generator chosen at the start (`frame_generator =
/// skodar`), and 1.2.2's own Streamline backend is not asked for.
pub fn wanted() -> bool {
    crate::dlssfg::skodar_asked()
}

/// The folder of Streamline's files.
fn folder() -> PathBuf {
    for name in ["LARP_SKODAR_PATH", "LARP_STREAMLINE_PATH", "LARP_STREAMLINE_DIR"] {
        if let Some(dir) = std::env::var_os(name).filter(|v| !v.is_empty()) {
            return PathBuf::from(dir);
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("streamline")))
        .unwrap_or_else(|| PathBuf::from("streamline"))
}

/// The library's exports.
struct Sl {
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    set_constants: abi::SlSetConstants,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
}

static SL: OnceLock<Sl> = OnceLock::new();

/// The per-feature functions, once the device is set.
struct Functions {
    dlssg_set_options: abi::SlDlssgSetOptions,
    dlssg_get_state: abi::SlDlssgGetState,
    reflex_set_options: abi::SlReflexSetOptions,
    reflex_sleep: abi::SlReflexSleep,
    pcl_set_marker: abi::SlPclSetMarker,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();

/// Why Streamline's frame generation is not there (empty before the start
/// looked); set once.
static MISSING: OnceLock<String> = OnceLock::new();
/// The most frames the card generates to each of the title's, as the driver
/// last said (1 until it says).
static MOST: AtomicU32 = AtomicU32::new(1);

/// What the options last given say: on, and frames generated to each of the
/// title's (0 off). One caller at a time.
struct Given {
    on: bool,
    count: u32,
}

static GIVEN: Mutex<Given> = Mutex::new(Given { on: false, count: 0 });

fn given() -> std::sync::MutexGuard<'static, Given> {
    GIVEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the driver last said after a present: the frames it showed for it
/// (the title's and the generated), and its status.
static SHOWN: AtomicU32 = AtomicU32::new(0);
static STATUS: AtomicU32 = AtomicU32::new(0);
/// Presents with frame generation on, since the start.
static PRESENTS_ON: AtomicU64 = AtomicU64::new(0);

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Loads Streamline and asks for frame generation and Reflex, where it was
/// chosen; before the host device is made. Fails soft: what is not there is
/// logged and left off.
/// An NVIDIA RTX 40 (Ada, AD10x) or RTX 50 (Blackwell, GB20x) card: PCI device ids 0x2680 to 0x2FFF
/// (RTX 30, Ampere, ends below 0x2600), the cards DLSS frame generation runs on.
fn ada_or_blackwell(vendor: u32, device: u32) -> bool {
    vendor == 0x10de && (0x2680..=0x2fff).contains(&device)
}

/// Whether any adapter of the system is an RTX 40 or 50 card ([`ada_or_blackwell`]).
fn rtx_40_or_50() -> bool {
    // SAFETY: plain DXGI enumeration; the factory and adapters are released when dropped.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return false };
        (0..16u32).map_while(|i| factory.EnumAdapters1(i).ok()).any(|adapter| {
            adapter.GetDesc1().is_ok_and(|d| ada_or_blackwell(d.VendorId, d.DeviceId))
        })
    }
}

/// Owner 2026-12-06: "make skodar automatic on 40/50". With the frame generator left at Automatic
/// and frames to generate, on an RTX 40/50 card with Streamline beside the program (the package ships
/// it), Skodar is chosen at the start; anything else stays as before. `LARP_SKODAR_AUTO=0` keeps the
/// layer's own DLSS frame generation for Automatic.
fn choose_automatically() {
    if std::env::var_os("LARP_SKODAR_AUTO").is_some_and(|v| v == "0")
        || !crate::dlssfg::automatic_with_frames()
        || !folder().join(INTERPOSER).is_file()
        || !rtx_40_or_50()
    {
        return;
    }
    tracing::info!("Skodar: chosen automatically (frame generator Automatic, an RTX 40/50 card, Streamline found; LARP_SKODAR_AUTO=0 keeps the layer's own)");
    crate::dlssfg::ask_generator(Some(5));
}

/// Loads Streamline and asks for frame generation and Reflex, where it was chosen; before the
/// host device is made, which then loads Vulkan from Streamline's interposer. Fails soft: what is
/// not there is logged and left off.
pub(crate) fn init() {
    // `LARP_FG_BACKEND=streamline` (the launcher's frame generation backend): Skodar.
    if std::env::var("LARP_FG_BACKEND").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "streamline" | "sl")) {
        crate::dlssfg::ask_generator(Some(5));
    }
    choose_automatically();
    if !crate::dlssfg::skodar_asked() {
        let _ = MISSING.set("not chosen at the start (frame_generator = skodar in the settings, then a restart)".into());
        return;
    }
    if let Err(why) = load_and_init() {
        tracing::warn!(folder = %folder().display(), "Skodar (Streamline): {why}; its frame generation is off for this run");
        let _ = MISSING.set(why);
    }
}

/// Whether the host device is to be made through Streamline's interposer ([`init`] loaded it).
pub(crate) fn loading() -> bool {
    SL.get().is_some() && MISSING.get().is_none()
}

/// The host device could not be made through Streamline's interposer: it is made again with the
/// system's loader, and Streamline's frame generation is off for the run.
pub(crate) fn device_failed(error: &dyn std::fmt::Display) {
    larp_d3d::use_loader(None);
    let why = format!("no device through Streamline's interposer ({error})");
    tracing::warn!("Skodar (Streamline): {why}; the device is made with the system's Vulkan, frame generation off");
    let _ = MISSING.set(why);
}

fn load_and_init() -> Result<(), String> {
    let dir = folder();
    let path = std::path::absolute(dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in {} (LARP_SKODAR_PATH)", dir.display()));
    }
    verify_signature(&path)?;
    let sl = match SL.get() {
        Some(sl) => sl,
        None => {
            let loaded = load(&path)?;
            SL.get_or_init(|| loaded)
        }
    };
    let dir_wide = wide(&dir);
    // Its own folder first, then DLSS's (the module's comment).
    let dlss_wide = std::env::var_os("LARP_DLSS_PATH").filter(|p| !p.is_empty()).map(|p| wide(Path::new(&p)));
    let paths: Vec<*const u16> = std::iter::once(dir_wide.as_ptr()).chain(dlss_wide.as_ref().map(|w| w.as_ptr())).collect();
    let log_dir = std::env::var_os("LARP_STREAMLINE_LOG").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from);
    let log_wide = log_dir.as_deref().map(wide);
    let features = [abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL];
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: paths.len() as u32,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads: only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_VULKAN,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != abi::RESULT_OK {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let luid = default_adapter_luid().ok_or("no graphics adapter")?;
    let supported = |feature: u32, name: &str| -> Result<(), String> {
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        let needs = requirements(sl, feature);
        if code == abi::RESULT_OK {
            tracing::info!(requirements = needs, "Streamline: {name} is supported on this card");
            Ok(())
        } else {
            let hint = match code {
                abi::RESULT_OS_DISABLED_HWS => " (turn on Hardware-accelerated GPU scheduling in Windows' graphics settings)",
                abi::RESULT_DRIVER_OUT_OF_DATE => " (update the NVIDIA driver)",
                _ => "",
            };
            Err(format!("{name} is not supported here: {} ({code}){hint}; {needs}", abi::result_name(code)))
        }
    };
    supported(abi::FEATURE_DLSS_G, "DLSS frame generation")?;
    supported(abi::FEATURE_REFLEX, "Reflex")?;
    // The host device loads Vulkan from the interposer: its device, swap chain and presents are
    // Streamline's to hook.
    larp_d3d::use_loader(Some(path.clone()));
    tracing::info!(library = %path.display(), sdk = "2.14.16", "Streamline loaded (manual hooking, no downloads); the host device loads Vulkan from it");
    Ok(())
}

fn requirements(sl: &Sl, feature: u32) -> String {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    if unsafe { (sl.get_feature_requirements)(feature, &mut r) } != abi::RESULT_OK {
        return "requirements not known".into();
    }
    format!(
        "OS {} (needs {}), driver {} (needs {}){}{}",
        r.os_version_detected,
        r.os_version_required,
        r.driver_version_detected,
        r.driver_version_required,
        if r.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
        if r.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
    )
}

/// The adapter the host device is made on (`crate::host` chooses it: the
/// default one, or a discrete card beside an integrated default), by its LUID.
fn default_adapter_luid() -> Option<larp_d3d::LUID> {
    crate::host::host_adapter_luid()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Guid(u32, u16, u16, [u8; 8]);

/// Checks the Authenticode signature of `path` (`WinVerifyTrust`, no
/// prompt, no revocation lookup).
fn verify_signature(path: &std::path::Path) -> Result<(), String> {
    #[repr(C)]
    struct FileInfo {
        size: u32,
        path: *const u16,
        file: *mut c_void,
        subject: *const Guid,
    }
    #[repr(C)]
    struct TrustData {
        size: u32,
        policy_callback_data: *mut c_void,
        sip_client_data: *mut c_void,
        ui_choice: u32,
        revocation_checks: u32,
        union_choice: u32,
        file: *mut FileInfo,
        state_action: u32,
        state_data: *mut c_void,
        url_reference: *const u16,
        provider_flags: u32,
        ui_context: u32,
        signature_settings: *mut c_void,
    }
    #[link(name = "wintrust")]
    unsafe extern "system" {
        fn WinVerifyTrust(window: *mut c_void, action: *const Guid, data: *mut TrustData) -> i32;
    }
    const GENERIC_VERIFY_V2: Guid = Guid(0x00aac56b, 0xcd44, 0x11d0, [0x8c, 0xc2, 0x00, 0xc0, 0x4f, 0xc2, 0x95, 0xee]);
    let name = wide(path);
    let mut file = FileInfo { size: size_of::<FileInfo>() as u32, path: name.as_ptr(), file: std::ptr::null_mut(), subject: std::ptr::null() };
    let mut data = TrustData {
        size: size_of::<TrustData>() as u32,
        policy_callback_data: std::ptr::null_mut(),
        sip_client_data: std::ptr::null_mut(),
        ui_choice: 2,        // WTD_UI_NONE
        revocation_checks: 0, // WTD_REVOKE_NONE
        union_choice: 1,     // WTD_CHOICE_FILE
        file: &mut file,
        state_action: 1, // WTD_STATEACTION_VERIFY
        state_data: std::ptr::null_mut(),
        url_reference: std::ptr::null(),
        provider_flags: 0x10, // WTD_REVOCATION_CHECK_NONE
        ui_context: 0,
        signature_settings: std::ptr::null_mut(),
    };
    // SAFETY: structures of the layouts `wintrust.h` gives, alive for the
    // calls; the state is closed again.
    let status = unsafe {
        let status = WinVerifyTrust(std::ptr::null_mut(), &GENERIC_VERIFY_V2, &mut data);
        data.state_action = 2; // WTD_STATEACTION_CLOSE
        WinVerifyTrust(std::ptr::null_mut(), &GENERIC_VERIFY_V2, &mut data);
        status
    };
    if status != 0 {
        return Err(format!("{} is not validly signed (WinVerifyTrust {:#010x})", path.display(), status as u32));
    }
    Ok(())
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    // The module stays loaded for the run.
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
    })
}

/// Streamline's own log lines: errors and warnings in the log (each the
/// first time and then every thousandth), the rest at debug.
unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    if text.contains("was not requested by the host") {
        return;
    }
    match kind {
        abi::LOG_ERROR | abi::LOG_WARN => {
            static SEEN: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);
            // Without its leading `[time][thread]` marks, which change.
            let key = text.rsplit(']').next().unwrap_or(text).trim().to_owned();
            let times = {
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let seen = seen.get_or_insert_with(Default::default);
                if seen.len() >= 4096 && !seen.contains_key(&key) {
                    1
                } else {
                    let n = seen.entry(key).or_insert(0);
                    *n += 1;
                    *n
                }
            };
            if times == 1 || times.is_multiple_of(1000) {
                if kind == abi::LOG_ERROR {
                    tracing::error!(target: "skodar", times, "{text}");
                } else {
                    tracing::warn!(target: "skodar", times, "{text}");
                }
            }
        }
        _ => tracing::debug!(target: "skodar", "{text}"),
    }
}

/// The host device is made, through Streamline's interposer (whose `vkCreateDevice` told
/// Streamline of it): its feature functions are fetched.
pub(crate) fn device_made() {
    let Some(sl) = SL.get() else { return };
    if MISSING.get().is_some() {
        return;
    }
    let fail = |why: String| {
        tracing::warn!("Streamline: {why}; its frame generation is off for this run");
        let _ = MISSING.set(why);
    };
    let function = |feature: u32, name: &CStr| -> Result<*mut c_void, String> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != abi::RESULT_OK || f.is_null() {
            return Err(format!("no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code)));
        }
        Ok(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            match function($feature, $name) {
                Ok(f) => unsafe { std::mem::transmute::<*mut c_void, $t>(f) },
                Err(why) => return fail(why),
            }
        };
    }
    let functions = Functions {
        dlssg_set_options: f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_sleep: f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        pcl_set_marker: f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
    };
    for (feature, name) in [(abi::FEATURE_DLSS_G, "DLSS frame generation"), (abi::FEATURE_REFLEX, "Reflex")] {
        let mut version = abi::FeatureVersion {
            base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
            version_sl: abi::Version::default(),
            version_ngx: abi::Version::default(),
        };
        // SAFETY: a structure to fill.
        if unsafe { (sl.get_feature_version)(feature, &mut version) } == abi::RESULT_OK {
            tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
        }
    }
    let _ = FUNCTIONS.set(functions);
    tracing::info!("Streamline: the host device was made through its interposer; its swap chain presents through Streamline");
}

/// Streamline's frame generation can run: loaded, and the host device made through its
/// interposer (so the swap chain presents through Streamline).
pub(crate) fn ready() -> bool {
    FUNCTIONS.get().is_some()
}

/// The most frames Streamline's frame generation makes to each of the
/// title's, or why it is not there. Before the swap chain is made, what the
/// start found.
pub fn offered() -> Result<u32, String> {
    if let Some(why) = MISSING.get() {
        return Err(why.clone());
    }
    if FUNCTIONS.get().is_none() {
        return Err("Streamline did not start".into());
    }
    Ok(MOST.load(Relaxed).max(1))
}

// Reflex, for `crate::reflex` while Streamline is in: Streamline's
// frame generation needs its sleep and markers to come through Streamline.

/// Streamline's Reflex can take the layer's sleep and markers.
pub(crate) fn reflex_ready() -> bool {
    FUNCTIONS.get().is_some()
}

/// The driver's low latency mode through Streamline: 0 off, 1 on, 2 on with
/// boost. Streamline's result.
pub(crate) fn reflex_mode(mode: u32) -> i32 {
    let Some(f) = FUNCTIONS.get() else { return -1 };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us: 0,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    // SAFETY: filled options.
    unsafe { (f.reflex_set_options)(&options) }
}

fn token(frame: u64) -> Option<*mut abi::FrameToken> {
    let sl = SL.get()?;
    let index = (frame as u32).max(1);
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == abi::RESULT_OK && !token.is_null()).then_some(token)
}

/// Reflex's sleep before the simulation of `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> i32 {
    let (Some(f), Some(token)) = (FUNCTIONS.get(), token(frame)) else { return -1 };
    // SAFETY: thread-safe per `sl_reflex.h` for a live frame token.
    unsafe { (f.reflex_sleep)(token) }
}

/// A latency marker (`NV_LATENCY_MARKER_TYPE`, the same numbers as
/// Streamline's `PCLMarker`) for `frame`.
pub(crate) fn reflex_marker(kind: u32, frame: u64) -> i32 {
    let (Some(f), Some(token)) = (FUNCTIONS.get(), token(frame)) else { return -1 };
    // SAFETY: thread-safe per `sl_pcl.h` for a live frame token.
    unsafe { (f.pcl_set_marker)(kind, token) }
}

/// What a frame gives frame generation: our copies of its depth and motion
/// vectors and what its upscaler dispatch said.
pub(crate) struct Frame<'a> {
    pub depth: &'a crate::res::Res,
    pub vectors: &'a crate::res::Res,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    /// FidelityFX's: multiplies the motion vectors into render pixels.
    pub vectors_scale: [f32; 2],
    /// In render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    pub planes: [f32; 2],
    /// Vertical, radians.
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    /// The title's camera for this frame and how it moved since the frame
    /// before ([`Camera`]); without it, a camera at the origin that never
    /// moves (the larp-framegen build's constants).
    pub camera: Option<Camera>,
    /// The frame's colour without the interface, at the back buffer's size,
    /// in the state given; tagged where there is one.
    pub hudless: Option<(&'a crate::res::Res, u32)>,
}

/// The title's camera as Streamline takes it (row vectors, its layout):
/// camera space to clip space and back, without jitter; this frame's clip
/// space to the frame before's and back; the camera's place and axes in the
/// world; and its projection.
#[derive(Clone, Copy)]
pub(crate) struct Camera {
    pub view_to_clip: abi::Float4x4,
    pub clip_to_view: abi::Float4x4,
    pub clip_to_prev_clip: abi::Float4x4,
    pub prev_clip_to_clip: abi::Float4x4,
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    pub near: f32,
    pub far: f32,
    /// Vertical, radians.
    pub fov: f32,
    pub aspect: f32,
}

const IDENTITY: abi::Float4x4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// A left-handed perspective projection in Streamline's layout (row
/// vectors): depth 0 at `near` and 1 at `far`, or reversed (Darner's).
fn projection(near: f32, far: f32, fov_y: f32, aspect: f32, inverted: bool) -> abi::Float4x4 {
    if !(near > 0.0 && fov_y > 0.0 && fov_y < std::f32::consts::PI && aspect > 0.0) {
        return IDENTITY;
    }
    let y = 1.0 / (fov_y * 0.5).tan();
    let x = y / aspect;
    let infinite = !far.is_finite() || far > 1e30 || far <= near;
    let (a, b) = match (infinite, inverted) {
        (false, false) => (far / (far - near), -near * far / (far - near)),
        (false, true) => (near / (near - far), far * near / (far - near)),
        (true, false) => (1.0, -near),
        (true, true) => (0.0, near),
    };
    [[x, 0.0, 0.0, 0.0], [0.0, y, 0.0, 0.0], [0.0, 0.0, a, 1.0], [0.0, 0.0, b, 0.0]]
}

/// The inverse of [`projection`]'s form.
fn unprojection(m: &abi::Float4x4) -> abi::Float4x4 {
    let (x, y, a, b) = (m[0][0], m[1][1], m[2][2], m[3][2]);
    if x == 0.0 || y == 0.0 || b == 0.0 {
        return IDENTITY;
    }
    [[1.0 / x, 0.0, 0.0, 0.0], [0.0, 1.0 / y, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, 1.0, -a / b]]
}

/// A frame's constants. With the title's camera ([`Frame::camera`]) its
/// matrices, place and axes, so DLSS-G knows how the camera moved between
/// the frames (what a moving object uncovers is placed by it). Without, as
/// Darner makes them: the projection made of the field of view, the aspect
/// and the depth range; camera motion only in the motion vectors, the camera
/// at the origin and clip-to-previous-clip the identity.
fn constants(f: &Frame) -> abi::Constants {
    let scale = |i: usize| {
        let s = if f.vectors_scale[i] == 0.0 { f.vectors_size[i] as f32 } else { f.vectors_scale[i] };
        s / f.vectors_size[i].max(1) as f32
    };
    if let Some(c) = &f.camera {
        return abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: c.view_to_clip,
            clip_to_camera_view: c.clip_to_view,
            clip_to_lens_clip: IDENTITY,
            clip_to_prev_clip: c.clip_to_prev_clip,
            prev_clip_to_clip: c.prev_clip_to_clip,
            jitter_offset: f.jitter,
            mvec_scale: [scale(0), scale(1)],
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: c.position,
            camera_up: c.up,
            camera_right: c.right,
            camera_fwd: c.forward,
            camera_near: c.near,
            camera_far: c.far,
            camera_fov: c.fov,
            camera_aspect_ratio: c.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(f.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(f.reset),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(f.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        };
    }
    let (near, far) = (f.planes[0].min(f.planes[1]), f.planes[0].max(f.planes[1]));
    let aspect = f.render[0].max(1) as f32 / f.render[1].max(1) as f32;
    let to_clip = projection(near, far, f.fov, aspect, f.depth_inverted);
    abi::Constants {
        base: abi::BaseStructure::new(abi::CONSTANTS, 2),
        camera_view_to_clip: to_clip,
        clip_to_camera_view: unprojection(&to_clip),
        clip_to_lens_clip: IDENTITY,
        clip_to_prev_clip: IDENTITY,
        prev_clip_to_clip: IDENTITY,
        jitter_offset: f.jitter,
        mvec_scale: [scale(0), scale(1)],
        camera_pinhole_offset: [0.0, 0.0],
        camera_pos: [0.0, 0.0, 0.0],
        camera_up: [0.0, 1.0, 0.0],
        camera_right: [1.0, 0.0, 0.0],
        camera_fwd: [0.0, 0.0, 1.0],
        camera_near: near,
        camera_far: far,
        camera_fov: f.fov,
        camera_aspect_ratio: aspect,
        motion_vectors_invalid_value: 0.0,
        depth_inverted: abi::boolean(f.depth_inverted),
        camera_motion_included: abi::TRUE,
        motion_vectors_3d: abi::FALSE,
        reset: abi::boolean(f.reset),
        orthographic_projection: abi::FALSE,
        motion_vectors_dilated: abi::FALSE,
        motion_vectors_jittered: abi::boolean(f.vectors_jittered),
        min_relative_linear_depth_object_separation: 40.0,
    }
}

/// The images tagged and a view of each (Streamline takes both), kept while Streamline's work at a
/// present may still read them: the newest [`VIEWS_KEPT`]. Each holds its resource, so that no
/// image made later takes a freed one's handle while its view is here.
static VIEWS: Mutex<Vec<(vk::Image, larp_vk::ImageView, crate::res::Res)>> = Mutex::new(Vec::new());
const VIEWS_KEPT: usize = 24;

/// A texture as Streamline tags it on Vulkan: the image, a view of it, its description and
/// layout (`GENERAL`, which every image of the host is in).
fn image(r: &crate::res::Res) -> Option<abi::Resource> {
    let t = r.texture()?;
    let raw = t.image();
    let view = {
        let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        match views.iter().find(|(image, ..)| *image == raw) {
            Some((_, view, _)) => view.raw,
            None => {
                let view = larp_vk::ImageView::whole(t, 0, larp_vk::ViewUse::Sampled).ok()?;
                let made = view.raw;
                if views.len() >= VIEWS_KEPT {
                    views.remove(0);
                }
                views.push((raw, view, r.clone()));
                made
            }
        }
    };
    let d = t.desc();
    let info = d.info();
    let mut resource = abi::Resource::texture(raw.as_raw() as *mut c_void, vk::ImageLayout::GENERAL.as_raw() as u32);
    resource.view = view.as_raw() as *mut c_void;
    resource.width = d.width;
    resource.height = d.height;
    resource.native_format = d.format.as_raw() as u32;
    resource.mip_levels = info.mip_levels;
    resource.array_layers = info.array_layers;
    resource.flags = info.flags.as_raw();
    resource.usage = info.usage.as_raw();
    Some(resource)
}

/// Before the host presents a title frame of `size` through Streamline's
/// swap chain: the frame's constants and tags (with `frame`, the inputs of
/// its upscaler dispatch; without, tags emptied: a menu or a load), and the
/// options for `count` frames generated to it (0 off), given when they
/// change. `number` is the frame's number in Reflex's markers. True if
/// frames are generated to it.
pub(crate) fn present(number: u64, frame: Option<&Frame>, size: [u32; 2], buffers: u32, count: u32) -> bool {
    if !ready() {
        return false;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return false };
    let Some(token) = token(number) else {
        once!(warn, number, "Streamline: no frame token; frames are presented as they are");
        return false;
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT);
    let mut given = given();
    let tagged = match frame {
        Some(f) if count > 0 => {
            let constants = constants(f);
            // SAFETY: constants for this frame and viewport.
            let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
            if code != abi::RESULT_OK {
                once!(warn, "Streamline frame generation: slSetConstants: {} ({code})", abi::result_name(code));
            }
            let (Some(mut depth), Some(mut vectors)) = (image(f.depth), image(f.vectors)) else {
                once!(warn, "Streamline frame generation: depth or motion vectors are not images; frames are presented as they are");
                return false;
            };
            // The colour without the interface where there is one; else the
            // tag emptied, so none of an earlier frame's is taken.
            let mut hudless = f.hudless.and_then(|(t, _)| image(t));
            let hudless_tag = match hudless.as_mut() {
                Some(r) => abi::ResourceTag::new(r, abi::BUFFER_HUDLESS_COLOR, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
                None => abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_HUDLESS_COLOR, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
            };
            let tags = [
                abi::ResourceTag::new(&mut depth, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.render)),
                abi::ResourceTag::new(&mut vectors, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.vectors_size)),
                hudless_tag,
            ];
            // SAFETY: tags of live textures in the state they are in at the
            // present, which follows the lists that wrote them on the queue.
            let tagged = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
            if tagged != abi::RESULT_OK {
                once!(warn, "Streamline frame generation: slSetTagForFrame: {} ({tagged})", abi::result_name(tagged));
            }
            once!(
                info,
                render = ?f.render,
                motion_vectors = ?f.vectors_size,
                picture = ?size,
                near = constants.camera_near,
                far = constants.camera_far,
                fov = constants.camera_fov,
                depth_inverted = f.depth_inverted,
                jitter = ?constants.jitter_offset,
                mvec_scale = ?constants.mvec_scale,
                camera = f.camera.is_some(),
                hudless = f.hudless.is_some(),
                "Streamline frame generation: the first frame with depth and motion vectors tagged"
            );
            // Said once each, when the title's camera or the colour without
            // the interface comes or goes.
            static HAD: AtomicU32 = AtomicU32::new(u32::MAX);
            let has = u32::from(f.camera.is_some()) | (u32::from(f.hudless.is_some()) << 1);
            if HAD.swap(has, Relaxed) != has {
                tracing::info!(
                    camera = f.camera.is_some(),
                    hudless = f.hudless.is_some(),
                    "Skodar: the title's camera (else a still one at the origin) and the colour without the interface, as given now"
                );
            }
            code == abi::RESULT_OK && tagged == abi::RESULT_OK
        }
        _ => {
            if given.on {
                // What was tagged may no longer hold what it did.
                let tags = [abi::BUFFER_DEPTH, abi::BUFFER_MOTION_VECTORS, abi::BUFFER_HUDLESS_COLOR]
                    .map(|kind| abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
                // SAFETY: null tags.
                unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
            }
            false
        }
    };
    let on = tagged && count > 0;
    let wanted = if on { count } else { 0 };
    if on != given.on || wanted != given.count {
        let mut options = abi::DlssgOptions::new(if on { abi::DLSSG_ON } else { abi::DLSSG_OFF });
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.num_back_buffers = buffers;
        options.color_width = size[0];
        options.color_height = size[1];
        options.on_error_callback = Some(present_error);
        options.num_frames_to_generate = 1;
        if on {
            // The most the driver makes for these back buffers and size.
            let mut state = abi::DlssgState::default();
            // SAFETY: a structure to fill, with the options it reads.
            let code = unsafe { (functions.dlssg_get_state)(&viewport, &mut state, &options) };
            let most = if code == abi::RESULT_OK { state.num_frames_to_generate_max.max(1) } else { 1 };
            MOST.store(most, Relaxed);
            options.num_frames_to_generate = count.min(most);
        }
        // SAFETY: filled options for the viewport, on the presenting thread.
        let code = unsafe { (functions.dlssg_set_options)(&viewport, &options) };
        tracing::info!(
            on,
            generated_each = if on { options.num_frames_to_generate } else { 0 },
            code,
            result = abi::result_name(code),
            "Streamline frame generation switched"
        );
        if code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM {
            given.on = on;
            given.count = wanted;
            if !on {
                SHOWN.store(0, Relaxed);
            }
        }
    }
    if given.on {
        let presents = PRESENTS_ON.fetch_add(1, Relaxed) + 1;
        if (presents == 1 || presents == 240)
            && let Some(host) = crate::host::host()
        {
            host.log_video_memory(if presents == 1 {
                "right before the first present with Streamline's frame generation on"
            } else {
                "240 presents with Streamline's frame generation on later"
            });
        }
    }
    given.on
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "Streamline frame generation: a present failed");
}

/// After the host's present through Streamline's swap chain: what the
/// driver showed for it, and a change of its status, for the log.
pub(crate) fn presented() {
    if !ready() || !given().on {
        return;
    }
    let Some(functions) = FUNCTIONS.get() else { return };
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT);
    // SAFETY: a structure to fill, no options.
    let code = unsafe { (functions.dlssg_get_state)(&viewport, &mut state, std::ptr::null()) };
    if code != abi::RESULT_OK {
        return;
    }
    SHOWN.store(state.num_frames_actually_presented, Relaxed);
    // The panel's shown rate (F9) counts the frames Streamline added to the present.
    crate::overlay::perf::presented_more(u64::from(state.num_frames_actually_presented.saturating_sub(1)));
    if state.num_frames_to_generate_max > 0 {
        MOST.store(state.num_frames_to_generate_max, Relaxed);
    }
    let before = STATUS.swap(state.status, Relaxed);
    if state.status != before {
        tracing::warn!(
            status = format_args!("{:#x}", state.status),
            "Streamline frame generation: status changed (0 fine, 1 picture too small, 2 Reflex not seen, 4 HDR format, \
             8 constants not valid, 16 back buffer index not asked)"
        );
    }
}

/// The host's swap chain buffers are about to be made again: frame
/// generation is off until the next present that tags a frame (Streamline
/// asks so).
pub(crate) fn resizing() {
    if !ready() {
        return;
    }
    let Some(functions) = FUNCTIONS.get() else { return };
    let mut given = given();
    if given.on {
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT);
        // SAFETY: filled options.
        unsafe { (functions.dlssg_set_options)(&viewport, &options) };
        given.on = false;
        given.count = 0;
        SHOWN.store(0, Relaxed);
    }
}

/// Frames the driver showed for the title's last presented one (its own and
/// the generated), 0 while Streamline's frame generation is off.
pub fn shown_each() -> u32 {
    SHOWN.load(Relaxed)
}

/// Frames generated to each of the title's as last given (0 off).
pub(crate) fn generating() -> u32 {
    let given = given();
    if given.on { given.count.min(MOST.load(Relaxed)) } else { 0 }
}

#[cfg(test)]
mod auto_tests {
    use super::ada_or_blackwell;

    #[test]
    fn rtx_40_and_50_cards_are_recognised_and_others_not() {
        assert!(ada_or_blackwell(0x10de, 0x2684)); // RTX 4090
        assert!(ada_or_blackwell(0x10de, 0x2c02)); // RTX 5080
        assert!(ada_or_blackwell(0x10de, 0x2f58)); // RTX 5070 Ti laptop
        assert!(!ada_or_blackwell(0x10de, 0x2204)); // RTX 3090 (Ampere)
        assert!(!ada_or_blackwell(0x10de, 0x2482)); // RTX 3070 Ti
        assert!(!ada_or_blackwell(0x1002, 0x2c02)); // not NVIDIA
    }
}
