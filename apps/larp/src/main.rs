//! `larp`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod copyback;
mod heap_events;
mod hooks;
mod inspect;
mod mfg;
mod mips;
mod pieces;
mod run;
mod shader;
mod subrender;
mod translate;
mod weather;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "bandaid",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`LARP_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted DXIL with dxil.dll's validator (`LARP_DXIL`,
        /// else the newest Windows SDK's).
        #[arg(long)]
        validate: bool,
        /// Also create a host pipeline for each emitted shader, on Vulkan as the layer makes
        /// it (`LARP_SOFTWARE=1`: on a software device too).
        #[arg(long)]
        pipelines: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<usize>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB")]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card.
        #[arg(long, value_name = "MB")]
        card_budget: Option<u64>,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the paths the environment gives (`LARP_GAME_DIR`,
    /// `LARP_CACHE_DIR`, `LARP_DATA_DIR`) and check them.
    Config,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// bandaid (`--features mimalloc`, a measuring build): mimalloc in place of the system heap for the layer's own
/// allocations.
#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// bandaid (`--features pgo-gen`, with `-Cprofile-generate`): the profile counts are written at
/// `LARP_PGO_WRITE_AT` seconds after the start (default 360) by a thread of their own, as the run's end stops the
/// process without a normal exit.
#[cfg(feature = "pgo-gen")]
fn pgo_writer() {
    unsafe extern "C" {
        fn __llvm_profile_write_file() -> i32;
    }
    let at = std::env::var("LARP_PGO_WRITE_AT").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(360);
    let _ = std::thread::Builder::new().name("larp-pgo-write".into()).spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(at));
        // SAFETY: the profiler runtime's own call, linked in by -Cprofile-generate.
        let r = unsafe { __llvm_profile_write_file() };
        tracing::info!(r, "profile counts written (pgo-gen)");
    });
}

/// The switches a plain `bandaid.exe run <exe> --execute` starts with (see README.md, "Default switches").
/// Each is set only if the environment does not name it already, so a value set by the user wins; a
/// value set to the empty string or to `off` turns the default off (the variable is then removed, as if
/// it had never been set).
const DEFAULT_SWITCHES: &[(&str, &str)] = &[
    ("LARP_PERF_OVERLAY", "1"),
    ("LARP_DEFER", "1"),
    ("LARP_DEFER_WORKERS", "8"),
    ("LARP_INSN_RECORD", "1"),
    ("LARP_D3D12_BACKGROUND", "0"),
    ("LARP_PATCH_CLZERO", "1"),
    ("LARP_FEED_COPY", "unlocked"),
    ("LARP_HEAP_LOOKS", "lean"),
    ("LARP_HEAP_AHEAD", "1"),
    ("LARP_FEED_SEND", "prepared"),
    ("LARP_TRIM", "1"),
    ("LARP_QOS", "high"),
    ("LARP_REPLAY", "lean"),
    ("LARP_EXEC_BATCH", "1"),
    ("LARP_OPUS", "lib"),
    ("LARP_INFLATE", "libdeflate"),
    ("LARP_PIECES", "fast"),
    ("LARP_PIECES_TAKE", "apart"),
    ("LARP_TEX_AHEAD", "1"),
    ("LARP_OVERLAY_THREAD", "1"),
    ("LARP_CHAIN_PRIO", "title"),
    ("LARP_LOCK_BOOST", "1"),
    ("LARP_CORES", "smt"),
    ("LARP_XLATE_PLACE", "slow-first"),
    ("LARP_NO_BOOST", "1"),
    ("LARP_ARENA_KEEP", "256"),
    ("LARP_HOST_DEDUPE", "1"),
    ("LARP_EXEC_HELP", "1"),
    ("LARP_COPY_FAST", "1"),
    ("LARP_VIEW_LEAKS", "1"),
    ("LARP_VIEW_FINISH_GUARD", "1"),
    ("LARP_AUDIO_MIX_UNLOCK", "1"),
    ("LARP_APU_AHEAD", "1"),
    ("LARP_DSP_AHEAD", "1"),
    ("LARP_MADE_YIELD", "1"),
    ("LARP_CARD_MARKS", "lists"),
    ("LARP_MESH_WARM", "1"),
    ("LARP_PIPE_SKIP", "colour"),
    ("LARP_INPLACE", "1"),
    ("LARP_CONTROLS", "mnk"),
    ("LARP_MOUSE_THREAD", "1"),
    ("LARP_AUDIO_HELPER", "fast"),
    ("LARP_WARM", "all"),
    ("LARP_BACKBUFFER_BUDGET", "fit"),
    ("LARP_DRIVER_CACHE_TRIM", "1"),
];

/// The file of pipeline keys `LARP_PIPE_PRELOAD` names by default: next to the executable when it lies
/// there, else in the cache folder.
const PIPE_PRELOAD_FILE: &str = "used-pipelines.txt";

/// Sets [`DEFAULT_SWITCHES`] and `LARP_PIPE_PRELOAD` ([`PIPE_PRELOAD_FILE`]) in this process's
/// environment, as described there.
fn default_switches() {
    let wanted = |name: &str| match std::env::var_os(name) {
        None => true,
        Some(v) if v.is_empty() || v.eq_ignore_ascii_case("off") => {
            // SAFETY: see below; the same single-threaded start.
            unsafe { std::env::remove_var(name) };
            false
        }
        Some(_) => false,
    };
    for &(name, value) in DEFAULT_SWITCHES {
        if wanted(name) {
            // SAFETY: called first thing in `main`, before any thread of this process is started and
            // before anything reads the environment; nothing else reads or writes it concurrently.
            unsafe { std::env::set_var(name, value) };
        }
    }
    // The file next to the executable when there is one, else the cache folder's (`LARP_CACHE_DIR`, else
    // `%LOCALAPPDATA%/larp/cache`, as the other caches): game-derived data, kept outside the source tree.
    let beside = std::env::current_exe().ok().and_then(|exe| Some(exe.parent()?.join(PIPE_PRELOAD_FILE)));
    let preload = beside.filter(|f| f.is_file()).or_else(|| {
        let cache = larp_core::Config::load().ok()?.cache_subdir("pipelines").ok()?;
        Some(cache.join(PIPE_PRELOAD_FILE))
    });
    if wanted("LARP_PIPE_PRELOAD")
        && let Some(file) = preload
    {
        // SAFETY: as above.
        unsafe { std::env::set_var("LARP_PIPE_PRELOAD", file) };
    }
}

fn main() -> Result<()> {
    default_switches();
    larp_core::logging::init();
    #[cfg(feature = "pgo-gen")]
    pgo_writer();
    larp_tracy::thread_name("larp-main");
    larp_tracy::wait_for_profiler();
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            list,
            jobs,
        } => {
            // `LARP_VIEW_LIMIT=<null slot>`: translate as on a host whose view heap is capped
            // there, with the end of the title's slots that follows from it.
            if let Some(n) = std::env::var("LARP_VIEW_LIMIT").ok().and_then(|v| v.parse().ok()) {
                larp_hle::translate_as_host(n);
            }
            translate::run(paths, validate, pipelines, list, jobs)
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            title_args,
        } => {
            if execute {
                // Before the D3D12 device, NGX and Streamline are made in `run`.
                mfg::load();
            }
            run::run(&exe, unimplemented, strict, execute, console, stream_budget, card_budget, &title_args)
        }
        Command::Config => show_config(),
    }
}

fn show_config() -> Result<()> {
    let cfg = larp_core::Config::load()?;
    let game = match &cfg.game_dir {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = larp_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the game directory (`LARP_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let game = larp_core::Config::load()?.game_dir;
    anyhow::ensure!(game.is_some(), "no paths given and LARP_GAME_DIR is not set");
    Ok(game.into_iter().collect())
}
