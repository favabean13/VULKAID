@echo off
rem Series S, saving what the game's auto-exposure passes read (bandaid-capture.exe): their shaders,
rem and on F5 the bytes each of their dispatches reads, to logs\capture (a few MB, no pictures).
rem Outdoors in daylight, press F5 once, wait 10 seconds, then quit. Send logs\capture and logs\play.log.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" -SeriesS -Exposure %*
pause
