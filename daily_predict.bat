@echo off
chcp 65001 >nul 2>&1
REM Adjust PYTHON path to your local Python installation
set PYTHON=python
set SCRIPT=%~dp0predict.py
set LOGFILE=%~dp0results\daily_predict.log

echo ----------------------------------------- >> "%LOGFILE%"
echo %date% %time% - Starting daily prediction >> "%LOGFILE%"

"%PYTHON%" "%SCRIPT%" >> "%LOGFILE%" 2>&1

if %ERRORLEVEL% EQU 0 (
    echo %date% %time% - SUCCESS >> "%LOGFILE%"
) else (
    echo %date% %time% - FAILED with exit code %ERRORLEVEL% >> "%LOGFILE%"
)

echo ----------------------------------------- >> "%LOGFILE%"
