@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
where python >nul 2>nul
if errorlevel 1 goto nopython
python auto_jump.py %*
goto done
:nopython
py -3 auto_jump.py %*
goto done
:done
echo.
pause
