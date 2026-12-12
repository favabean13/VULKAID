@echo off
rem Series S with crash diagnostics: GPU breadcrumbs (how far each GPU job ran before a fault)
rem and every barrier written to logs\play.log. Slower than series-s.cmd; for crash reports.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" -SeriesS -Diagnostics %*
pause
