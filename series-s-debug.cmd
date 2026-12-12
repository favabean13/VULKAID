@echo off
rem Series S with crash diagnostics: GPU breadcrumbs (how far each GPU job ran before a fault)
rem and every barrier written to logs\play.log. Slower than series-s.cmd; for crash reports.
set LARP_VK_BREADCRUMBS=1
set LARP_VK_BARRIER_LOG=1
call "%~dp0series-s.cmd" %*
