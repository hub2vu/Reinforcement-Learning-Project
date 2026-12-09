@echo off
rem clean_ws simulation switch. Double-click to start; Ctrl+C in this window stops everything.
rem Extra words go to the script, e.g.  sim_start.bat legacy   or   sim_start.bat arm:=false
wsl.exe -d SIMULATION -- bash -c "exec ~/clean_ws/tools/sim_start.sh %*"
pause
