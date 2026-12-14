@echo off
rem Series S with frame capture (bandaid-capture.exe, a build with diagnostics): pictures of the
rem frames go to logs\capture. In the world, press F5 once: every target of the next frame is
rem saved there too (the game stands for a while). Then close the game and send logs\capture
rem and logs\play.log.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" -SeriesS -Capture %*
pause
