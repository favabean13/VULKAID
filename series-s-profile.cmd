@echo off
rem Series S with the time breakdown: where bandaid spends each frame's processor time (each
rem part of a draw's translation and binding, by thread) and the card's time, written to
rem logs\play.log every few seconds. Play a few minutes in the world, then send logs\play.log.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" -SeriesS -Profile %*
pause
