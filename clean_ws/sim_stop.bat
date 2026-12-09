@echo off
rem Stops whatever sim_start left running (use this if the start window was closed without Ctrl+C).
wsl.exe -d SIMULATION -- bash -c "exec ~/clean_ws/tools/sim_start.sh stop"
pause
