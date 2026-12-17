@echo off
rem Series S with the Khronos validation layer's synchronization checks (install the Vulkan SDK
rem from vulkan.lunarg.com first): reads of memory a copy or draw is still writing go to
rem logs\play.log. Much slower than series-s.cmd; for flashing geometry. Play a minute, then close.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch.ps1" -SeriesS -Validation -Sync %*
pause
