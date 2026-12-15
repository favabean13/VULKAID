//! `options.ini` as `scripts\launch.ps1` reads it: `key = value` lines, `;` or `#` starts a comment, a key left
//! out keeps launch.ps1's default. Read whole and written back whole, with only the value of a changed line
//! replaced: its comments, blank lines, spacing, line ends and byte-order mark stay as they were.

use std::path::{Path, PathBuf};

/// The keys launch.ps1 takes, with its defaults for a key left out.
pub const KEYS: [(&str, &str); 14] = [
    ("frame_rate", "60"),
    ("resolution", "default"),
    ("display_mode", "window"),
    ("monitor", "main"),
    ("priority", "normal"),
    ("ds_triggers", "auto"),
    ("ds_lightbar", "default"),
    ("stream_budget", "default"),
    ("warm_up", "all"),
    ("mfg_unlocker", "off"),
    ("cache_dir", "default"),
    ("data_dir", "default"),
    ("dlss_dir", "none"),
    ("fsr_dir", "none"),
];

/// A row of the launcher that sets one of the game's switches at the start (`scripts\launch.ps1`'s `$extra`
/// table holds the same keys and what each value sets).
pub struct Extra {
    pub key: &'static str,
    pub label: &'static str,
    pub default: &'static str,
    /// What options.ini holds, and what the row shows for it.
    pub values: &'static [(&'static str, &'static str)],
}

pub const EXTRAS: [Extra; 26] = [
    Extra { key: "first_person", label: "First person", default: "default", values: &[("default", "Default (F10)"), ("off", "Off"), ("on", "On")] },
    Extra { key: "hdr", label: "HDR", default: "off", values: &[("off", "Off (SDR)"), ("on", "HDR10")] },
    Extra { key: "hud_placement", label: "HUD placement", default: "default", values: &[("default", "Default (F10)"), ("centered", "Centered"), ("edges", "Radar at the screen's edge")] },
    Extra { key: "hud_scale", label: "HUD scale", default: "default", values: &[("default", "Default (F10)"), ("50%", "50%"), ("75%", "75%"), ("100%", "100%"), ("125%", "125%"), ("150%", "150%")] },
    Extra { key: "upscaler", label: "Upscaler", default: "default", values: &[("default", "Default (F10)"), ("dlss", "NVIDIA DLSS"), ("dlss-rr", "DLSS Ray Reconstruction"), ("fsr", "AMD FSR"), ("dittosr", "DittoSR"), ("off", "Off")] },
    Extra { key: "upscaler_quality", label: "Upscaler quality", default: "default", values: &[("default", "Default (F10)"), ("dlaa", "DLAA (native)"), ("ultra-quality", "Ultra quality"), ("quality", "Quality"), ("balanced", "Balanced"), ("performance", "Performance"), ("ultra-performance", "Ultra performance")] },
    Extra { key: "sharpening", label: "Sharpening", default: "default", values: &[("default", "Default (F10)"), ("off", "Off"), ("0.1", "0.1"), ("0.2", "0.2"), ("0.3", "0.3"), ("0.4", "0.4"), ("0.5", "0.5"), ("0.6", "0.6"), ("0.7", "0.7"), ("0.8", "0.8"), ("0.9", "0.9"), ("1", "1")] },
    Extra { key: "luma_sharpen", label: "Luma sharpen", default: "off", values: &[("off", "Off"), ("0.2", "0.2"), ("0.4", "0.4 (light)"), ("0.65", "0.65 (medium)"), ("0.8", "0.8"), ("1.0", "1.0 (strong)")] },
    Extra { key: "rr_model", label: "RR model", default: "default", values: &[("default", "Default"), ("d", "D"), ("e", "E"), ("f", "F")] },
    Extra { key: "frame_generation", label: "Frame generation", default: "default", values: &[("default", "Default (F10)"), ("off", "Off"), ("2x", "2x"), ("3x", "3x"), ("4x", "4x")] },
    Extra { key: "frame_generator", label: "Frame generator", default: "default", values: &[("default", "Default (F10)"), ("dlss", "NVIDIA DLSS"), ("fsr", "AMD FSR"), ("mvfg", "MVFG"), ("ditto", "Ditto"), ("skodar", "Skodar")] },
    Extra { key: "fg_backend", label: "Frame gen. backend", default: "native", values: &[("native", "Native"), ("streamline", "NVIDIA Streamline")] },
    Extra { key: "exposure", label: "Exposure", default: "default", values: &[("default", "Default (F10)"), ("-2.0", "-2.0 EV"), ("-1.5", "-1.5 EV"), ("-1.0", "-1.0 EV"), ("-0.75", "-0.75 EV"), ("-0.5", "-0.5 EV"), ("-0.25", "-0.25 EV"), ("0.0", "Off"), ("+0.25", "+0.25 EV"), ("+0.5", "+0.5 EV"), ("+0.75", "+0.75 EV"), ("+1.0", "+1.0 EV"), ("+1.5", "+1.5 EV"), ("+2.0", "+2.0 EV")] },
    Extra { key: "vibrance", label: "Vibrance", default: "off", values: &[("-0.3", "-0.3 (less colour)"), ("-0.15", "-0.15"), ("off", "Off"), ("0.15", "0.15 (light)"), ("0.3", "0.3 (medium)"), ("0.5", "0.5 (strong)")] },
    Extra { key: "texture_detail", label: "Texture detail", default: "default", values: &[("default", "Default (F10)"), ("full", "Full"), ("1-down", "1 level down"), ("2-down", "2 levels down")] },
    Extra { key: "vignette", label: "Vignette", default: "on", values: &[("on", "On"), ("off", "Off")] },
    Extra { key: "screen_overlay", label: "Screen overlay", default: "on", values: &[("on", "On"), ("off", "Off")] },
    Extra { key: "lens_flare", label: "Lens flare", default: "on", values: &[("on", "On"), ("off", "Off")] },
    Extra { key: "depth_of_field", label: "Depth of field", default: "on", values: &[("on", "On"), ("off", "Off")] },
    Extra { key: "mouse_look", label: "Mouse look", default: "direct", values: &[("direct", "1:1 camera"), ("stick", "Right stick")] },
    Extra { key: "mouse_sensitivity", label: "Look sensitivity", default: "default", values: &[("0.1", "0.1"), ("0.25", "0.25"), ("0.5", "0.5"), ("0.75", "0.75"), ("default", "1.0"), ("1.25", "1.25"), ("1.5", "1.5"), ("2", "2.0"), ("3", "3.0")] },
    Extra { key: "mouse_invert", label: "Invert mouse Y", default: "off", values: &[("off", "Off"), ("on", "On")] },
    Extra { key: "vehicle_camera", label: "Vehicle camera", default: "auto", values: &[("auto", "Centre after 1.5 s"), ("off", "Stay where turned"), ("on", "The game's")] },
    Extra { key: "prompts", label: "Button prompts", default: "auto", values: &[("auto", "Auto"), ("keys", "Key caps"), ("playstation", "PlayStation"), ("xbox", "Xbox")] },
    Extra { key: "movies", label: "Movies", default: "play", values: &[("play", "Play"), ("logos", "Skip logos and intros"), ("all", "Skip all")] },
    Extra { key: "log_level", label: "Log detail", default: "full", values: &[("full", "Full (for bug reports)"), ("warnings", "Warnings only")] },
];

/// The row of `key`, if it is one of [`EXTRAS`].
pub fn extra(key: &str) -> Option<&'static Extra> {
    EXTRAS.iter().find(|e| e.key == key)
}

/// What launch.ps1's default for `key` is.
pub fn default_of(key: &str) -> &'static str {
    KEYS.iter().find(|k| k.0 == key).map(|k| k.1).or_else(|| extra(key).map(|e| e.default)).unwrap_or("")
}

/// The file as the repository has it, with launch.ps1's defaults: written when there is no options.ini, and the
/// source of the help text for a key whose comment is missing from the file.
pub const TEMPLATE: &str = "\
; What series-x.cmd and series-s.cmd start the game with: read at each launch.

; Frames a second the game aims for: 30, 40, 60. The game's own is 30. It wins over the
; frame-rate cap of the menu in the game (F10).
frame_rate = 60

; The game's output size: default (F10's choice, else the largest size that fits your main screen),
; or a size, as 1920x1080.
; A size wider than 16:9 (2560x1080, 3440x1440) runs natively ultrawide.
resolution = default

; How the game's window starts: window (a window with a frame) or borderless (a borderless
; window over its whole monitor, fullscreen without exclusive mode). Alt+Enter in the game
; switches between the two at any time.
display_mode = window

; Which display the game's window opens on: main, or a display's number as Windows numbers
; them (Settings > System > Display: 2, 3). With default resolution the game takes that
; display's size; with display_mode = borderless it covers that display.
monitor = main

; The game's budget for streamed textures and geometry in MB: default, or a number lower than
; the game's own (6236 as a Series X, 3977 as a Series S), as 2000. For a card whose memory
; fills (the VRAM row of the panel, F9). The game drops texture detail to fit; too low and
; textures load and drop in turn. A number at or above the game's own changes nothing.
stream_budget = default

; Which compiled pipelines the start prepares: all (every pipeline the game is known to make, about
; 90,000, built while the menu waits: a long first start after each new build or driver, then quick
; ones, no compiling in play) or used (those earlier runs drew with, about 5,000: a quick start,
; others are made the first time they are drawn, which can stutter once).
warm_up = all

; MFG Unlocker (a third party's winmm.dll, github.com/dashdogy/MFG-Unlocker; not shipped):
; on loads it, from bin\\winmm.dll, bin\\mfg\\winmm.dll or mfg\\winmm.dll, for DLSS frame generation on
; RTX 20 and 30 cards (then chosen in F10). off: not loaded.
mfg_unlocker = off

; The priority Windows gives the game's process: normal, above or high. Higher can steady frame
; times when other programs are busy.
priority = normal

; A DualSense's adaptive triggers (weapons, the R2 notch when driving, trigger rumble): auto (on
; whenever a DualSense is connected), on or off.
ds_triggers = auto

; The light bar of a DualSense or DualShock 4: default (magenta on a DualSense, as the
; PlayStation version), red, amber, white, magenta, or off (left as the pad has it).
ds_lightbar = default

; The view from the character's eyes, on foot and driving: default (the F10 menu's choice), off or
; on. F7 switches it in the game too.
first_person = default

; HDR10 output: off, or on. With on and Windows' HDR turned on for the display, the game renders
; HDR and it is shown in HDR10 at the display's own brightness; with Windows' HDR off it stays
; SDR.
hdr = off

; Where the radar sits on an ultrawide output: default (the F10 menu's choice), centered, or edges
; (at the screen's edge).
hud_placement = default

; The radar's size on an ultrawide output: default (the F10 menu's choice), 50%, 75%, 100%, 125%
; or 150%.
hud_scale = default

; What upscales the game's picture: default (the F10 menu's choice), dlss, dlss-rr (DLSS with Ray
; Reconstruction), fsr, dittosr or off (the game's own). DLSS and FSR need their folders
; (dlss_dir, fsr_dir).
upscaler = default

; The size the game renders at before the upscaler: default (the F10 menu's choice), dlaa (the
; full size), ultra-quality, quality, balanced, performance or ultra-performance (a third of each
; side).
upscaler_quality = default

; The upscaler's sharpening: default (the F10 menu's choice), off, or a strength from 0.1 to 1.
sharpening = default

; A sharpening of the picture's brightness alone, after the upscaler: off, 0.2, 0.4, 0.65, 0.8 or
; 1.0.
luma_sharpen = off

; DLSS Ray Reconstruction's model: default, d, e or f. Only with upscaler = dlss-rr.
rr_model = default

; Pictures made between the game's frames: default (the F10 menu's choice), off, 2x, 3x or 4x. It
; does not make the game itself run faster.
frame_generation = default

; What makes those pictures: default (the F10 menu's choice), dlss, fsr, mvfg, ditto or skodar.
frame_generator = default

; How DLSS frame generation is reached: native, or streamline (NVIDIA Streamline).
fg_backend = native

; The picture's brightness, in EV: default (the F10 menu's choice), or from -2.0 (darker) through
; 0.0 (off) to +2.0 (brighter).
exposure = default

; More or less colour in the picture: off, or -0.3, -0.15, 0.15, 0.3 or 0.5.
vibrance = off

; The detail of the game's textures: default (the F10 menu's choice), full, 1-down or 2-down (each
; level a quarter of the memory).
texture_detail = default

; The game's darkening toward the screen's edges: on or off. A change translates the shaders of it
; again, once.
vignette = on

; The full-screen texture the game blends over the picture: on or off. A change translates the
; shaders of it again, once.
screen_overlay = on

; The game's lens flares (ghosts, halos and star streaks of bright lights): on or off. A change
; translates the shaders of it again, once.
lens_flare = on

; The blur of what is nearer or farther than the focus: on or off (everything in focus). A change
; translates the shaders of it again, once.
depth_of_field = on

; How the mouse turns the camera: direct (1:1) or stick (as the pad's right stick). A controls.ini
; wins over it.
mouse_look = direct

; The mouse's speed: default (1.0), or 0.1, 0.25, 0.5, 0.75, 1.25, 1.5, 2 or 3. A controls.ini
; wins over it.
mouse_sensitivity = default

; The mouse's up and down swapped: off or on. A controls.ini wins over it.
mouse_invert = off

; The camera behind a vehicle with the mouse: auto (it centres 1.5 s after the mouse last moved),
; off (it stays where turned) or on (the game's own centring).
vehicle_camera = auto

; The pictures of the buttons the game shows: auto (key caps with the keyboard and mouse or no pad,
; PlayStation symbols with a DualSense or DualShock 4, else the game's Xbox buttons), keys (the keys
; controls.ini binds, as key caps), playstation or xbox.
prompts = auto

; The game's videos: play, logos (the logos and intros are skipped) or all (every video is
; skipped).
movies = play

; What logs\\play.log holds: full (for bug reports) or warnings (warnings and errors alone).
log_level = full

; Where the translated shaders and compiled pipelines are kept, and the game's saves and
; settings: default is larp's own folders (%LOCALAPPDATA%\\larp\\cache and \\data), so what larp
; already compiled is used. Or a folder, as D:\\larp\\cache. Neither may be inside this folder.
cache_dir = default
data_dir = default

; The folders of the DLSS and FSR libraries (nvngx_dlss.dll, nvngx_dlssd.dll; amd_fidelityfx_vk.dll),
; or none. The upscaler, its mode and sharpening are then set in the game, in the F10 menu.
dlss_dir = none
fsr_dir = none
";

pub struct Ini {
    pub path: PathBuf,
    lines: Vec<String>,
    crlf: bool,
    bom: bool,
    /// The file is not there (yet): the template stands in for it.
    pub missing: bool,
}

/// Where a line's comment starts (launch.ps1: `[;#].*$`), or its end.
fn comment_at(line: &str) -> usize {
    line.find([';', '#']).unwrap_or(line.len())
}

/// A value line's key (lower case, as launch.ps1 takes it) and value (unquoted), or `None` for a blank or comment
/// line. A line with text but no `=` gives the key with no value.
fn parse(line: &str) -> Option<(String, Option<String>)> {
    let code = line[..comment_at(line)].trim();
    if code.is_empty() {
        return None;
    }
    match code.split_once('=') {
        Some((k, v)) => Some((k.trim().to_ascii_lowercase(), Some(v.trim().trim_matches('"').to_owned()))),
        None => Some((code.to_ascii_lowercase(), None)),
    }
}

fn split_lines(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = text.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l).to_owned()).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

impl Ini {
    pub fn load(path: &Path) -> Self {
        match std::fs::read(path) {
            Ok(bytes) => {
                let bom = bytes.starts_with(&[0xEF, 0xBB, 0xBF]);
                let text = String::from_utf8_lossy(if bom { &bytes[3..] } else { &bytes }).into_owned();
                let crlf = text.contains("\r\n") || !text.contains('\n');
                Self { path: path.to_owned(), lines: split_lines(&text), crlf, bom, missing: false }
            }
            Err(_) => Self { path: path.to_owned(), lines: split_lines(TEMPLATE), crlf: true, bom: false, missing: true },
        }
    }

    /// The value launch.ps1 would take for `key` (its last line), or its default.
    pub fn get(&self, key: &str) -> String {
        self.lines
            .iter()
            .filter_map(|l| parse(l))
            .filter(|(k, _)| k == key)
            .filter_map(|(_, v)| v)
            .last()
            .unwrap_or_else(|| default_of(key).to_owned())
    }

    /// What launch.ps1 would refuse: lines that are not an option, and values outside its rules.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        for line in &self.lines {
            if let Some((k, v)) = parse(line) {
                if v.is_none() || !(KEYS.iter().any(|(key, _)| *key == k) || extra(&k).is_some()) {
                    out.push(format!("options.ini: not an option: {}", line.trim()));
                }
            }
        }
        for key in KEYS.iter().map(|k| k.0).chain(EXTRAS.iter().map(|e| e.key)) {
            if let Some(why) = check(key, &self.get(key)) {
                out.push(format!("options.ini: {why}"));
            }
        }
        out
    }

    /// Sets `key` to `value`: the last line of the key has its value replaced (its spacing, quotes and comment
    /// kept); a key with no line gets one at the end. Then writes the file.
    pub fn set(&mut self, key: &str, value: &str) -> std::io::Result<()> {
        let at = self.lines.iter().rposition(|l| parse(l).is_some_and(|(k, v)| k == key && v.is_some()));
        match at {
            Some(i) => {
                let line = &self.lines[i];
                let cut = comment_at(line);
                let (code, comment) = line.split_at(cut);
                let eq = code.find('=').unwrap_or(code.len());
                let after = &code[eq + 1..];
                let lead = &after[..after.len() - after.trim_start().len()];
                let trail = if comment.is_empty() { "" } else { &after[after.trim_end().len()..] };
                let quoted = after.trim().starts_with('"');
                let v = if quoted { format!("\"{value}\"") } else { value.to_owned() };
                let lead = if lead.is_empty() { " " } else { lead };
                self.lines[i] = format!("{}={lead}{v}{trail}{comment}", &code[..eq]);
            }
            None => self.lines.push(format!("{key} = {value}")),
        }
        self.save()
    }

    fn save(&mut self) -> std::io::Result<()> {
        let end = if self.crlf { "\r\n" } else { "\n" };
        let mut text = String::new();
        if self.bom {
            text.push('\u{FEFF}');
        }
        for l in &self.lines {
            text.push_str(l);
            text.push_str(end);
        }
        let tmp = self.path.with_extension("ini.tmp");
        std::fs::write(&tmp, text.as_bytes())?;
        std::fs::rename(&tmp, &self.path).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
        self.missing = false;
        Ok(())
    }

    /// The comment over `key`'s line in the file (the block of `;` lines above it, past the other keys of its
    /// group), as one paragraph; the template's when the file has none.
    pub fn help(&self, key: &str) -> String {
        help_in(&self.lines, key).unwrap_or_else(|| help_in(&split_lines(TEMPLATE), key).unwrap_or_default())
    }
}

fn help_in(lines: &[String], key: &str) -> Option<String> {
    let at = lines.iter().rposition(|l| parse(l).is_some_and(|(k, _)| k == key))?;
    let mut i = at;
    // Up past the other value lines of its group.
    while i > 0 && parse(&lines[i - 1]).is_some() {
        i -= 1;
    }
    let mut block = Vec::new();
    while i > 0 {
        let t = lines[i - 1].trim();
        if t.starts_with(';') || t.starts_with('#') {
            block.push(t.trim_start_matches([';', '#']).trim().to_owned());
            i -= 1;
        } else {
            break;
        }
    }
    if block.is_empty() {
        return None;
    }
    block.reverse();
    Some(block.join(" "))
}

/// launch.ps1's rule for `key`, or `None` when `value` passes (`-notin` and `-notmatch` take any case).
pub fn check(key: &str, value: &str) -> Option<String> {
    let v = value.to_ascii_lowercase();
    if let Some(e) = extra(key) {
        let listed = e.values.iter().any(|(text, _)| text.eq_ignore_ascii_case(&v));
        let all = e.values.iter().map(|(text, _)| *text).collect::<Vec<_>>().join(", ");
        return (!listed).then(|| format!("{key} is one of {all}, not {value}"));
    }
    let digits = |s: &str, min: usize, max: usize| {
        s.len() >= min && s.len() <= max && s.bytes().all(|b| b.is_ascii_digit()) && !s.starts_with('0')
    };
    match key {
        "frame_rate" if !["30", "40", "60"].contains(&v.as_str()) => {
            Some(format!("frame_rate is 30, 40 or 60, not {value}"))
        }
        "warm_up" if !["used", "all"].contains(&v.as_str()) => Some(format!("warm_up is used or all, not {value}")),
        "monitor" if v != "main" && !digits(&v, 1, 2) => Some(format!("monitor is main or a display's number (as 2), not {value}")),
        "priority" if !["normal", "above", "high"].contains(&v.as_str()) => {
            Some(format!("priority is normal, above or high, not {value}"))
        }
        "ds_triggers" if !["auto", "on", "off"].contains(&v.as_str()) => {
            Some(format!("ds_triggers is auto, on or off, not {value}"))
        }
        "ds_lightbar" if !["default", "red", "amber", "white", "magenta", "off"].contains(&v.as_str()) => {
            Some(format!("ds_lightbar is default, red, amber, white, magenta or off, not {value}"))
        }
        "display_mode" if !["window", "borderless"].contains(&v.as_str()) => {
            Some(format!("display_mode is window or borderless, not {value}"))
        }
        "mfg_unlocker" if !["off", "on"].contains(&v.as_str()) => Some(format!("mfg_unlocker is off or on, not {value}")),
        "stream_budget" if v != "default" && !digits(&v, 1, 7) => {
            Some(format!("stream_budget is default or a number of MB (as 2000), not {value}"))
        }
        "resolution"
            if v != "default"
                && !v.split_once('x').is_some_and(|(w, h)| digits(w, 3, 5) && digits(h, 3, 5)) =>
        {
            Some(format!("resolution is default or a size (as 1920x1080), not {value}"))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_keeps_layout() {
        let dir = std::env::temp_dir().join(format!("bandaid-launcher-ini-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("options.ini");
        let text = "; head\r\n\r\n; rate\r\nframe_rate   =  60   ; note\r\nresolution = \"default\"\r\n";
        std::fs::write(&path, text).unwrap();
        let mut ini = Ini::load(&path);
        assert_eq!(ini.get("frame_rate"), "60");
        assert_eq!(ini.get("resolution"), "default");
        assert_eq!(ini.get("cache_dir"), "default");
        assert_eq!(ini.help("frame_rate"), "rate");
        ini.set("frame_rate", "40").unwrap();
        ini.set("resolution", "2560x1080").unwrap();
        ini.set("fsr_dir", "D:\\fsr").unwrap();
        let out = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            out,
            "; head\r\n\r\n; rate\r\nframe_rate   =  40   ; note\r\nresolution = \"2560x1080\"\r\nfsr_dir = D:\\fsr\r\n"
        );
        assert!(ini.problems().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rules() {
        assert!(check("frame_rate", "50").is_some());
        assert!(check("frame_rate", "30").is_none());
        assert!(check("stream_budget", "0").is_some());
        assert!(check("stream_budget", "2000").is_none());
        assert!(check("resolution", "3440x1440").is_none());
        assert!(check("resolution", "Default").is_none());
        assert!(check("resolution", "34x1440").is_some());
    }

    #[test]
    fn extras_are_whole() {
        let lines = split_lines(TEMPLATE);
        for e in &EXTRAS {
            assert!(e.values.iter().any(|(v, _)| *v == e.default), "{}: default not listed", e.key);
            assert!(check(e.key, e.default).is_none());
            assert!(check(e.key, "no such value").is_some());
            assert!(!KEYS.iter().any(|k| k.0 == e.key), "{}: also in KEYS", e.key);
            assert!(help_in(&lines, e.key).is_some_and(|h| !h.is_empty()), "{}: no help in the template", e.key);
            let line = lines.iter().filter_map(|l| parse(l)).find(|(k, _)| k == e.key);
            assert_eq!(line.and_then(|(_, v)| v).as_deref(), Some(e.default), "{}: template value", e.key);
        }
    }

    #[test]
    fn template_help() {
        let lines = split_lines(TEMPLATE);
        assert!(help_in(&lines, "data_dir").unwrap().starts_with("Where the translated shaders"));
        assert!(help_in(&lines, "fsr_dir").unwrap().starts_with("The folders of the DLSS"));
    }
}
