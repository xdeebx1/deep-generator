@echo off
setlocal
cd /d "%~dp0"
echo.
echo   Deep Generator
echo   --------------
echo   Serving this folder on http://localhost:8000
echo   Press Ctrl+C to stop.
echo.
start "" http://localhost:8000
where py >nul 2>nul
if %errorlevel%==0 goto :usepy
where python >nul 2>nul
if %errorlevel%==0 goto :usepython
where npx >nul 2>nul
if %errorlevel%==0 goto :usenpx
echo Python or Node.js not found.
echo Install Python from https://www.python.org/downloads/ (tick "Add python.exe to PATH")
echo then run this file again.
pause
exit /b 1

:usepy
py -m http.server 8000
goto :done

:usepython
python -m http.server 8000
goto :done

:usenpx
npx --yes http-server -p 8000 -c-1
goto :done

:done
pause
