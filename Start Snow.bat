@echo off
setlocal
if not exist "%~dp0Snow.exe" (
  echo Snow.exe is missing from this folder.
  exit /b 1
)
start "" /D "%~dp0" "%~dp0Snow.exe" %*
exit /b %errorlevel%
