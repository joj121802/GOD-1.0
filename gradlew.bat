@echo off
setlocal
set GRADLE_VERSION=9.9.3
where gradle >nul 2>nul
if %ERRORLEVEL% EQU 0 (
  gradle %*
  exit /b %ERRORLEVEL%
)
set BASE_DIR=%USERPROFILE%\.gradle\god-bootstrap
set GRADLE_HOME=%BASE_DIR%\gradle-%GRADLE_VERSION%
if not exist "%GRADLE_HOME%\bin\gradle.bat" (
  if not exist "%BASE_DIR%" mkdir "%BASE_DIR%"
  echo Baixando Gradle %GRADLE_VERSION%...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://services.gradle.org/distributions/gradle-%GRADLE_VERSION%-bin.zip' -OutFile '%BASE_DIR%\gradle-%GRADLE_VERSION%-bin.zip'; Expand-Archive -Force '%BASE_DIR%\gradle-%GRADLE_VERSION%-bin.zip' '%BASE_DIR%'"
  if errorlevel 1 exit /b 1
  del "%BASE_DIR%\gradle-%GRADLE_VERSION%-bin.zip"
)
call "%GRADLE_HOME%\bin\gradle.bat" %*
exit /b %ERRORLEVEL%
