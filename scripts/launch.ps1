# Starts the game with bandaid (target\release\bandaid.exe, built as README.md says), in its window,
# and waits for it to end. Started by series-x.cmd (the game sees an Xbox Series X) and series-s.cmd
# (which passes -SeriesS); both hand on -Intro, which keeps the game's intro video. series-s-debug.cmd
# passes -Diagnostics too: crash diagnostics on (the GPU's breadcrumbs, every barrier in the log).
# series-s-crash.cmd passes -Crumbs: the breadcrumbs alone, at close to the game's own speed.
# series-s-validate.cmd passes -Validation as well: the Khronos validation layer (the Vulkan SDK's)
# checks every Vulkan call, and what it finds goes to the log. -TextMenu (given to any of them, as
# `series-s-debug.cmd -TextMenu`) draws the F9 panel and the F10 menu as text panels, not with ImGui.
# series-s-capture.cmd passes -Capture: bandaid-capture.exe (built with diagnostics) runs instead, and
# saves pictures of the frames to logs\capture; F5 in the world saves every target of one frame.
# -Shaders <hash>,... saves those shaders' code; -DrawBytes <hash>,... (with -Capture) the bytes those
# programs read in the frame F5 saves.
#
# The game's program is read from game-dir.txt (configure.cmd writes it), the rest from options.ini,
# both in this folder, at each launch. The log is logs\play.log here (written anew at each launch).
# The shader cache and the game's saves and settings go where options.ini says: by default larp's
# own folders (%LOCALAPPDATA%\larp\cache and \data), so a cache larp made is used as it is.
param([switch]$Intro, [switch]$SeriesS, [switch]$Diagnostics, [switch]$Crumbs, [switch]$Validation, [switch]$Sync, [switch]$TextMenu, [switch]$Profile, [switch]$Capture, [switch]$Exposure, [switch]$Triangles, [string]$Shaders, [string]$DrawBytes)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $PSScriptRoot
# A release keeps bandaid.exe beside this script (bin\); a source tree builds it into target\release.
$exe = Join-Path $PSScriptRoot 'bandaid.exe'
if (-not (Test-Path $exe)) { $exe = Join-Path $here 'target\release\bandaid.exe' }
if (-not (Test-Path $exe)) { throw "no $exe`: build it first (cargo build --release -p larp)" }
# -Exposure (series-s-exposure.cmd): -Capture for the auto-exposure passes alone: their shaders and,
# in the frame F5 saves, the bytes they read, without the frames' pictures or targets (a few MB).
if ($Exposure) {
    $Capture = $true
    $exposureChain = '5e436c09,92298455,d511f57a,214cae4f,e622b718,414c1700,00fae014,7affbd5b,23d507cb,b0095eb5'
    if (-not $Shaders) { $Shaders = $exposureChain }
    if (-not $DrawBytes) { $DrawBytes = '214cae4f,e622b718,23d507cb,b0095eb5,00fae014,5e436c09,92298455,d511f57a' }
}
# -Capture: the build with diagnostics beside it (cargo build --release -p larp --features diagnostics).
if ($Capture) {
    $exe = Join-Path (Split-Path -Parent $exe) 'bandaid-capture.exe'
    if (-not (Test-Path $exe)) { throw "no ${exe}: the capture build is not in this package" }
}
# bandaid draws with Vulkan: its loader comes with the graphics driver.
$vulkan = Join-Path $env:SystemRoot 'System32\vulkan-1.dll'
if (-not (Test-Path $vulkan)) { throw "no ${vulkan}: install the graphics card's driver (NVIDIA, AMD or Intel)" }

$gameFile = Join-Path $here 'game-dir.txt'
if (-not (Test-Path $gameFile)) { throw 'no game-dir.txt: run configure.cmd first' }
$title = (Get-Content $gameFile -TotalCount 1).Trim([char]0xFEFF).Trim()
# A folder (as configure.cmd once wrote): its one program.
if (Test-Path $title -PathType Container) {
    $programs = @(Get-ChildItem $title -Filter *.exe -File)
    if ($programs.Count -ne 1) { throw "not one .exe in ${title}: run configure.cmd again" }
    $title = $programs[0].FullName
}
if (-not (Test-Path $title -PathType Leaf)) { throw "no game at ${title}: run configure.cmd again" }

# options.ini: `key = value` lines, `;` starts a comment. A key left out keeps the value below.
$ini = Join-Path $here 'options.ini'
$opt = @{ frame_rate = '60'; stream_budget = 'default'; warm_up = 'all'; mfg_unlocker = 'off'; resolution = 'default'; display_mode = 'window'; monitor = 'main'; priority = 'normal'; ds_triggers = 'auto'; ds_lightbar = 'default'; cache_dir = 'default'; data_dir = 'default'; dlss_dir = 'none'; fsr_dir = 'none' }
# The launcher's other rows: each key's default, its values, and the switches a value sets (a value with none
# leaves the game's own or the F10 menu's choice). The launcher's table of them is apps\bandaid-launcher\src\ini.rs.
$extra = [ordered]@{
    first_person = @{ default = 'default'; values = @('default', 'off', 'on'); sets = @{ 'off' = @('LARP_FIRST_PERSON', '0'); 'on' = @('LARP_FIRST_PERSON', '1') } }
    hdr = @{ default = 'off'; values = @('off', 'on'); sets = @{ 'on' = @('LARP_HDR', '1') } }
    hud_placement = @{ default = 'default'; values = @('default', 'centered', 'edges'); sets = @{ 'centered' = @('LARP_HUD_PLACEMENT', 'centered'); 'edges' = @('LARP_HUD_PLACEMENT', 'screen edges') } }
    hud_scale = @{ default = 'default'; values = @('default', '50%', '75%', '100%', '125%', '150%'); sets = @{ '50%' = @('LARP_HUD_SCALE', '50%'); '75%' = @('LARP_HUD_SCALE', '75%'); '100%' = @('LARP_HUD_SCALE', '100%'); '125%' = @('LARP_HUD_SCALE', '125%'); '150%' = @('LARP_HUD_SCALE', '150%') } }
    upscaler = @{ default = 'default'; values = @('default', 'dlss', 'dlss-rr', 'fsr', 'dittosr', 'off'); sets = @{ 'dlss' = @('LARP_UPSCALER', 'dlss'); 'dlss-rr' = @('LARP_UPSCALER', 'dlss-rr'); 'fsr' = @('LARP_UPSCALER', 'fsr'); 'dittosr' = @('LARP_UPSCALER', 'dittosr'); 'off' = @('LARP_UPSCALER', 'off') } }
    upscaler_quality = @{ default = 'default'; values = @('default', 'dlaa', 'ultra-quality', 'quality', 'balanced', 'performance', 'ultra-performance'); sets = @{ 'dlaa' = @('LARP_UPSCALER_SCALE', '1'); 'ultra-quality' = @('LARP_UPSCALER_SCALE', '0.77'); 'quality' = @('LARP_UPSCALER_SCALE', '0.6667'); 'balanced' = @('LARP_UPSCALER_SCALE', '0.58'); 'performance' = @('LARP_UPSCALER_SCALE', '0.5'); 'ultra-performance' = @('LARP_UPSCALER_SCALE', '0.3334') } }
    sharpening = @{ default = 'default'; values = @('default', 'off', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1'); sets = @{ 'off' = @('LARP_SHARPENING', 'off'); '0.1' = @('LARP_SHARPENING', '0.1'); '0.2' = @('LARP_SHARPENING', '0.2'); '0.3' = @('LARP_SHARPENING', '0.3'); '0.4' = @('LARP_SHARPENING', '0.4'); '0.5' = @('LARP_SHARPENING', '0.5'); '0.6' = @('LARP_SHARPENING', '0.6'); '0.7' = @('LARP_SHARPENING', '0.7'); '0.8' = @('LARP_SHARPENING', '0.8'); '0.9' = @('LARP_SHARPENING', '0.9'); '1' = @('LARP_SHARPENING', '1') } }
    luma_sharpen = @{ default = 'off'; values = @('off', '0.2', '0.4', '0.65', '0.8', '1.0'); sets = @{ '0.2' = @('LARP_LUMASHARPEN', '0.2'); '0.4' = @('LARP_LUMASHARPEN', '0.4'); '0.65' = @('LARP_LUMASHARPEN', '0.65'); '0.8' = @('LARP_LUMASHARPEN', '0.8'); '1.0' = @('LARP_LUMASHARPEN', '1.0') } }
    rr_model = @{ default = 'default'; values = @('default', 'd', 'e', 'f'); sets = @{ 'd' = @('LARP_DLSS_RR_PRESET', 'd'); 'e' = @('LARP_DLSS_RR_PRESET', 'e'); 'f' = @('LARP_DLSS_RR_PRESET', 'f') } }
    frame_generation = @{ default = 'default'; values = @('default', 'off', '2x', '3x', '4x'); sets = @{ 'off' = @('LARP_FRAME_GENERATION', 'off'); '2x' = @('LARP_FRAME_GENERATION', '2x'); '3x' = @('LARP_FRAME_GENERATION', '3x'); '4x' = @('LARP_FRAME_GENERATION', '4x') } }
    frame_generator = @{ default = 'default'; values = @('default', 'dlss', 'fsr', 'mvfg', 'ditto', 'skodar'); sets = @{ 'dlss' = @('LARP_FRAME_GENERATOR', 'dlss'); 'fsr' = @('LARP_FRAME_GENERATOR', 'fsr'); 'mvfg' = @('LARP_FRAME_GENERATOR', 'mvfg'); 'ditto' = @('LARP_FRAME_GENERATOR', 'ditto'); 'skodar' = @('LARP_FRAME_GENERATOR', 'skodar') } }
    fg_backend = @{ default = 'native'; values = @('native', 'streamline'); sets = @{ 'streamline' = @('LARP_FG_BACKEND', 'streamline') } }
    exposure = @{ default = 'default'; values = @('default', '-2.0', '-1.5', '-1.0', '-0.75', '-0.5', '-0.25', '0.0', '+0.25', '+0.5', '+0.75', '+1.0', '+1.5', '+2.0'); sets = @{ '-2.0' = @('LARP_EXPOSURE', '-2.0'); '-1.5' = @('LARP_EXPOSURE', '-1.5'); '-1.0' = @('LARP_EXPOSURE', '-1.0'); '-0.75' = @('LARP_EXPOSURE', '-0.75'); '-0.5' = @('LARP_EXPOSURE', '-0.5'); '-0.25' = @('LARP_EXPOSURE', '-0.25'); '0.0' = @('LARP_EXPOSURE', '0.0'); '+0.25' = @('LARP_EXPOSURE', '0.25'); '+0.5' = @('LARP_EXPOSURE', '0.5'); '+0.75' = @('LARP_EXPOSURE', '0.75'); '+1.0' = @('LARP_EXPOSURE', '1.0'); '+1.5' = @('LARP_EXPOSURE', '1.5'); '+2.0' = @('LARP_EXPOSURE', '2.0') } }
    vibrance = @{ default = 'off'; values = @('-0.3', '-0.15', 'off', '0.15', '0.3', '0.5'); sets = @{ '-0.3' = @('LARP_VIBRANCE', '-0.3'); '-0.15' = @('LARP_VIBRANCE', '-0.15'); '0.15' = @('LARP_VIBRANCE', '0.15'); '0.3' = @('LARP_VIBRANCE', '0.3'); '0.5' = @('LARP_VIBRANCE', '0.5') } }
    texture_detail = @{ default = 'default'; values = @('default', 'full', '1-down', '2-down'); sets = @{ 'full' = @('LARP_TEXTURE_DETAIL', '0'); '1-down' = @('LARP_TEXTURE_DETAIL', '1'); '2-down' = @('LARP_TEXTURE_DETAIL', '2') } }
    vignette = @{ default = 'on'; values = @('on', 'off'); sets = @{ 'off' = @('LARP_NO_VIGNETTE', '1') } }
    screen_overlay = @{ default = 'on'; values = @('on', 'off'); sets = @{ 'off' = @('LARP_NO_SCREEN_OVERLAY', '1') } }
    lens_flare = @{ default = 'on'; values = @('on', 'off'); sets = @{ 'off' = @('LARP_NO_LENS_FLARE', '1') } }
    depth_of_field = @{ default = 'on'; values = @('on', 'off'); sets = @{ 'off' = @('LARP_NO_DOF', '1') } }
    mouse_look = @{ default = 'direct'; values = @('direct', 'stick'); sets = @{ 'stick' = @('LARP_MOUSE_MODE', 'stick') } }
    mouse_sensitivity = @{ default = 'default'; values = @('0.1', '0.25', '0.5', '0.75', 'default', '1.25', '1.5', '2', '3'); sets = @{ '0.1' = @('LARP_MOUSE_SENS', '0.1'); '0.25' = @('LARP_MOUSE_SENS', '0.25'); '0.5' = @('LARP_MOUSE_SENS', '0.5'); '0.75' = @('LARP_MOUSE_SENS', '0.75'); '1.25' = @('LARP_MOUSE_SENS', '1.25'); '1.5' = @('LARP_MOUSE_SENS', '1.5'); '2' = @('LARP_MOUSE_SENS', '2'); '3' = @('LARP_MOUSE_SENS', '3') } }
    mouse_invert = @{ default = 'off'; values = @('off', 'on'); sets = @{ 'on' = @('LARP_MOUSE_INVERT_Y', '1') } }
    vehicle_camera = @{ default = 'auto'; values = @('auto', 'off', 'on'); sets = @{ 'off' = @('LARP_VEHICLE_AUTO_CENTER', 'off'); 'on' = @('LARP_VEHICLE_AUTO_CENTER', 'on') } }
    prompts = @{ default = 'auto'; values = @('auto', 'keys', 'playstation', 'xbox'); sets = @{ 'keys' = @('LARP_PROMPTS', 'keys'); 'playstation' = @('LARP_PROMPTS', 'playstation'); 'xbox' = @('LARP_PROMPTS', 'xbox') } }
    movies = @{ default = 'play'; values = @('play', 'logos', 'all'); sets = @{ 'logos' = @('LARP_SKIP_BINK', '1'); 'all' = @('LARP_SKIP_BINK', 'all') } }
    log_level = @{ default = 'full'; values = @('full', 'warnings'); sets = @{ 'warnings' = @('LARP_LOG', 'warn') } }
}
foreach ($k in $extra.Keys) { $opt[$k] = $extra[$k].default }
if (Test-Path $ini) {
    foreach ($line in Get-Content $ini) {
        $t = ($line -replace '[;#].*$', '').Trim()
        if (-not $t) { continue }
        $k, $v = $t -split '=', 2 | ForEach-Object { $_.Trim() }
        $k = $k.ToLowerInvariant()
        if ($null -eq $v -or -not $opt.ContainsKey($k)) { throw "${ini}: not an option: $line" }
        $opt[$k] = $v.Trim('"')
    }
}
foreach ($k in $extra.Keys) {
    if ($opt[$k] -notin $extra[$k].values) { throw "${ini}: $k is one of $($extra[$k].values -join ', '), not $($opt[$k])" }
}
if ($opt['frame_rate'] -notin '30', '40', '60') {
    throw "${ini}: frame_rate is 30, 40 or 60, not $($opt['frame_rate'])"
}
if ($opt['stream_budget'] -notmatch '^(default|[1-9][0-9]{0,6})$') {
    throw "${ini}: stream_budget is default or a number of MB (as 2000), not $($opt['stream_budget'])"
}
if ($opt['monitor'] -notmatch '^(main|[1-9][0-9]?)$') {
    throw "${ini}: monitor is main or a display's number (as 2), not $($opt['monitor'])"
}
if ($opt['priority'] -notin 'normal', 'above', 'high') {
    throw "${ini}: priority is normal, above or high, not $($opt['priority'])"
}
if ($opt['ds_triggers'] -notin 'auto', 'on', 'off') {
    throw "${ini}: ds_triggers is auto, on or off, not $($opt['ds_triggers'])"
}
if ($opt['ds_lightbar'] -notin 'default', 'red', 'amber', 'white', 'magenta', 'off') {
    throw "${ini}: ds_lightbar is default, red, amber, white, magenta or off, not $($opt['ds_lightbar'])"
}
if ($opt['display_mode'] -notin 'window', 'borderless') {
    throw "${ini}: display_mode is window or borderless, not $($opt['display_mode'])"
}
if ($opt['mfg_unlocker'] -notin 'off', 'on') {
    throw "${ini}: mfg_unlocker is off or on, not $($opt['mfg_unlocker'])"
}
if ($opt['warm_up'] -notin 'used', 'all') {
    throw "${ini}: warm_up is used or all, not $($opt['warm_up'])"
}
if ($opt['resolution'] -notmatch '^(default|[1-9][0-9]{2,4}x[1-9][0-9]{2,4})$') {
    throw "${ini}: resolution is default or a size (as 1920x1080), not $($opt['resolution'])"
}

# Only bandaid's settings: no LARP_ switch is taken over from the shell this is started in.
Get-ChildItem env:LARP_* | ForEach-Object { Remove-Item "env:$($_.Name)" }
$switches = [ordered]@{
    LARP_PERF_OVERLAY = '1'; LARP_DEFER = '1'; LARP_DEFER_WORKERS = '8'; LARP_INSN_RECORD = '1'
    LARP_D3D12_BACKGROUND = '0'; LARP_PATCH_CLZERO = '1'; LARP_FEED_COPY = 'unlocked'; LARP_HEAP_LOOKS = 'lean'
    LARP_HEAP_AHEAD = '1'; LARP_FEED_SEND = 'prepared'; LARP_TRIM = '1'; LARP_QOS = 'high'
    LARP_REPLAY = 'lean'; LARP_EXEC_BATCH = '1'; LARP_OPUS = 'lib'; LARP_INFLATE = 'libdeflate'
    LARP_PIECES = 'fast'; LARP_PIECES_TAKE = 'apart'; LARP_TEX_AHEAD = '1'; LARP_OVERLAY_THREAD = '1'
    LARP_CHAIN_PRIO = 'title'; LARP_LOCK_BOOST = '1'; LARP_CORES = 'smt'; LARP_XLATE_PLACE = 'slow-first'
    LARP_NO_BOOST = '1'; LARP_ARENA_KEEP = '256'; LARP_HOST_DEDUPE = '1'; LARP_EXEC_HELP = '1'
    LARP_COPY_FAST = '1'; LARP_VIEW_LEAKS = '1'; LARP_VIEW_FINISH_GUARD = '1'; LARP_AUDIO_MIX_UNLOCK = '1'
    LARP_APU_AHEAD = '1'; LARP_DSP_AHEAD = '1'; LARP_MADE_YIELD = '1'; LARP_CARD_MARKS = 'lists'
    LARP_MESH_WARM = '1'; LARP_PIPE_SKIP = 'wide'; LARP_COMPILE_ASYNC = '1'; LARP_INPLACE = '1'; LARP_CONTROLS = 'mnk'
    LARP_MOUSE_THREAD = '1'; LARP_MENU = 'imgui'; LARP_AUDIO_HELPER = 'fast'; LARP_WARM = 'all'; LARP_BACKBUFFER_BUDGET = 'fit'; LARP_DRIVER_CACHE_TRIM = '1'
    LARP_COPY_SLABS = '1'; LARP_ONE_MAKER = '1'; LARP_BUFFER_AHEAD = '1'; LARP_PLANE_COMPOSITE = '1'; LARP_HEAP_COPY_COMPACT = '1'
}
foreach ($k in $switches.Keys) { Set-Item "env:$k" $switches[$k] }
# -Diagnostics: how far each GPU job ran when the device is lost, and each barrier ahead of its call.
if ($Diagnostics) {
    $env:LARP_VK_BREADCRUMBS = '1'
    $env:LARP_VK_BARRIER_LOG = '1'
    Write-Host 'diagnostics: on (LARP_VK_BREADCRUMBS, LARP_VK_BARRIER_LOG); the game runs slower'
}
# -Crumbs: how far each GPU job ran when the device is lost, without the barrier log's cost.
if ($Crumbs) {
    $env:LARP_VK_BREADCRUMBS = '1'
    Write-Host 'breadcrumbs: on (LARP_VK_BREADCRUMBS)'
}
# -Profile: where each frame's processor time goes (each part of a draw's translation and binding,
# by thread) and the card's time, in logs\play.log every few seconds.
if ($Profile) {
    $env:LARP_PAR_WAITS = '1'
    $env:LARP_PAR_PARTS = '1'
    $env:LARP_CARD_TIMES = '1'
    Write-Host 'profile: on (LARP_PAR_WAITS, LARP_PAR_PARTS, LARP_CARD_TIMES)'
}
# -Validation: the Khronos validation layer checks every Vulkan call (installed with the Vulkan SDK).
if ($Validation) {
    $env:LARP_VK_VALIDATION = '1'
    $layer = Get-ItemProperty -Path 'HKLM:\SOFTWARE\Khronos\Vulkan\ExplicitLayers' -ErrorAction SilentlyContinue
    $found = $layer -and ($layer.PSObject.Properties.Name | Where-Object { $_ -like '*VkLayer_khronos_validation.json' })
    if ($found -or $env:VULKAN_SDK) {
        Write-Host 'validation: on (LARP_VK_VALIDATION); the game runs much slower'
    } else {
        Write-Host 'validation: asked for, but no Vulkan SDK found (https://vulkan.lunarg.com): the layer may not load'
    }
}
# -Sync: the layer's synchronization checks alone (reads of memory a copy or draw is still writing),
# the other checks off: for flashing geometry and data races. Slower still than -Validation's.
if ($Sync) {
    $env:VK_KHRONOS_VALIDATION_VALIDATE_SYNC = 'true'
    $env:VK_KHRONOS_VALIDATION_VALIDATE_CORE = 'false'
    $env:VK_KHRONOS_VALIDATION_CHECK_IMAGE_LAYOUT = 'false'
    $env:VK_KHRONOS_VALIDATION_DUPLICATE_MESSAGE_LIMIT = '3'
    Write-Host 'validation: synchronization checks only'
}
# -Triangles (series-s-triangles.cmd): three switches against the stretched triangles at once:
# ray tracing's positions' pool given all its memory up front (no tile mappings), title memory
# copied to the card only with no submission in flight (slower), strip cuts on list draws.
if ($Triangles) {
    $env:LARP_RT_WHOLE = '1'
    $env:LARP_REFRESH_WAIT = '1'
    $env:LARP_LIST_RESTART = '1'
    Write-Host 'triangles test: on (LARP_RT_WHOLE, LARP_REFRESH_WAIT, LARP_LIST_RESTART)'
}
# -Capture: pictures of the frames in logs\capture (each 8th in the world, every 16th before it), and
# on F5 every target the next frame draws to, with its operations.
if ($Capture) {
    $captureDir = Join-Path $here 'logs\capture'
    if (Test-Path $captureDir) { Remove-Item -Recurse -Force $captureDir }
    New-Item -ItemType Directory -Force $captureDir | Out-Null
    $env:LARP_CAPTURE = $captureDir
    if ($Exposure) {
        $env:LARP_CAPTURE_BYTES_ONLY = '1'
        Write-Host "capture: the exposure passes, to $captureDir; outdoors in daylight press F5 once, wait 10 s, then quit"
    } else {
        $env:LARP_CAPTURE_WORLD = '1'
        Write-Host "capture: on, to $captureDir; press F5 in the world to save every target of a frame"
    }
}
# -Shaders <hash>[,...]: those shaders as the game gave them and as translated, to logs\shaders
# (logs\capture\shaders with -Capture), for a bug report about them.
if ($Shaders) {
    $shaderDir = Join-Path $here $(if ($Capture) { 'logs\capture\shaders' } else { 'logs\shaders' })
    if (Test-Path $shaderDir) { Remove-Item -Recurse -Force $shaderDir }
    New-Item -ItemType Directory -Force $shaderDir | Out-Null
    $env:LARP_SHADER_SAVE = $shaderDir
    $env:LARP_SHADER_SAVE_HASHES = $Shaders
    Write-Host "shaders: $Shaders saved to $shaderDir"
}
# -DrawBytes <hash>[,...] (with -Capture): in the frame F5 saves, the bytes each draw or dispatch of
# those programs reads from its buffers, to frame-<n>-bytes.txt.
if ($DrawBytes) {
    if (-not $Capture) { throw '-DrawBytes goes with -Capture (series-s-capture.cmd)' }
    $env:LARP_DUMP_DRAW_BYTES = $DrawBytes
    Write-Host "draw bytes: $DrawBytes in the frame F5 saves"
}
# -TextMenu: the F9 panel and the F10 menu drawn as the layer's text panels, not with Dear ImGui.
if ($TextMenu) {
    $env:LARP_MENU = 'text'
    Write-Host 'menu: text panels (not ImGui)'
}
# A folder given relative (as libs\dlss in a release) is under this folder, wherever bandaid is started from.
foreach ($k in 'cache_dir', 'data_dir', 'dlss_dir', 'fsr_dir') {
    if ($opt[$k] -notin 'default', 'none' -and -not [IO.Path]::IsPathRooted($opt[$k])) { $opt[$k] = Join-Path $here $opt[$k] }
}
$env:LARP_FRAME_RATE = $opt['frame_rate']
# warm_up = used: only the pipelines earlier runs drew with made at the start (LARP_WARM=used), not every listed one.
if ($opt['warm_up'] -eq 'used') { $env:LARP_WARM = 'used' }
# mfg_unlocker = on: the MFG Unlocker's winmm.dll is loaded before the graphics device (LARP_MFG_UNLOCKER=1).
if ($opt['mfg_unlocker'] -eq 'on') { $env:LARP_MFG_UNLOCKER = '1' }
# display_mode = borderless: the window starts borderless over its monitor (LARP_DISPLAY_MODE); Alt+Enter switches.
if ($opt['display_mode'] -eq 'borderless') { $env:LARP_DISPLAY_MODE = 'borderless' }
# monitor = a number: the window opens on that display (LARP_MONITOR).
if ($opt['monitor'] -ne 'main') { $env:LARP_MONITOR = $opt['monitor'] }
# ds_triggers on/off and ds_lightbar fix what the DualSense gets (LARP_DS_TRIGGERS, LARP_DS_LIGHTBAR); auto/default leave it.
if ($opt['ds_triggers'] -eq 'on') { $env:LARP_DS_TRIGGERS = '1' } elseif ($opt['ds_triggers'] -eq 'off') { $env:LARP_DS_TRIGGERS = '0' }
if ($opt['ds_lightbar'] -ne 'default') { $env:LARP_DS_LIGHTBAR = $opt['ds_lightbar'] }
# The other rows' switches ($extra): name, value pairs for the value chosen.
foreach ($k in $extra.Keys) {
    $set = $extra[$k].sets[$opt[$k].ToLowerInvariant()]
    for ($i = 0; $set -and $i -lt $set.Count; $i += 2) { Set-Item "env:$($set[$i])" $set[$i + 1] }
}
if ($opt['resolution'] -ne 'default') { $env:LARP_RESOLUTION = $opt['resolution'] }
if ($opt['cache_dir'] -ne 'default') { $env:LARP_CACHE_DIR = $opt['cache_dir'] }
if ($opt['data_dir'] -ne 'default') { $env:LARP_DATA_DIR = $opt['data_dir'] }
if ($opt['dlss_dir'] -ne 'none') { $env:LARP_DLSS_PATH = $opt['dlss_dir'] }
if ($opt['fsr_dir'] -ne 'none') { $env:LARP_FSR_PATH = $opt['fsr_dir'] }

$logs = Join-Path $here 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs 'play.log'
Set-Location $here
$args_ = @('run', "`"$title`"", '--execute')
if ($SeriesS) { $args_ += @('--console', 'series-s') }
if ($opt['stream_budget'] -ne 'default') { $args_ += @('--stream-budget', $opt['stream_budget']) }
$args_ += '--'
if (-not $Intro) { $args_ += '-skipToIIS' }
Write-Host "game: $title, as an Xbox Series $(if ($SeriesS) { 'S' } else { 'X' })"
Write-Host "options.ini: $($opt['frame_rate']) frames a second, resolution $($opt['resolution']), stream budget $($opt['stream_budget'])"
Write-Host "cache: $(if ($env:LARP_CACHE_DIR) { $env:LARP_CACHE_DIR } else { 'larp''s own (%LOCALAPPDATA%\larp\cache)' })"
Write-Host "log:  $log"
$p = Start-Process -FilePath $exe -ArgumentList $args_ -NoNewWindow -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
$null = $p.Handle
# priority: the game's process priority class (options.ini; normal leaves Windows' own).
if ($opt['priority'] -ne 'normal') {
    try { $p.PriorityClass = $(if ($opt['priority'] -eq 'high') { 'High' } else { 'AboveNormal' }) }
    catch { Write-Host "priority: not set ($($_.Exception.Message))" }
}
$p.WaitForExit()
Get-Content "$log.err" | Add-Content $log
Remove-Item -LiteralPath "$log.err"
Write-Host "exit $($p.ExitCode)"
exit $p.ExitCode
