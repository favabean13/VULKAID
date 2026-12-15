@echo off
rem Series S with the GPU's breadcrumbs alone (how far each GPU job ran before a fault):
rem close to series-s.cmd's speed, for a crash the slower debug run does not reach.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" -SeriesS -Crumbs %*
pause
