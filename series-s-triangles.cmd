@echo off
rem Series S with three switches against the stretched triangles at once: ray tracing's positions'
rem pool given all its memory up front, title memory copied to the card only when no GPU work is
rem in flight (a little slower), and strip cuts on list draws. Play where the triangles showed,
rem then send logs\play.log.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" -SeriesS -Triangles %*
pause
