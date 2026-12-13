@echo off
rem Series S with crash diagnostics and the Khronos validation layer (install the Vulkan SDK
rem from vulkan.lunarg.com first): every Vulkan call is checked, and what the layer finds is
rem written to logs\play.log. Much slower than series-s.cmd; for finding what crashes the GPU.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" -SeriesS -Diagnostics -Validation %*
pause
