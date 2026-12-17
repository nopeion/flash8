@echo off
rem Launch flash8 OpenAI-compatible HTTP/SSE server.
rem Usage: scripts\flash8_server.bat <path\to\model.gguf> [ctx=262144] [port=8080]
rem Optional env vars: F8_MODEL (default model path), F8_EXTRA (extra CLI flags)
setlocal
set "EXE=%~dp0..\build\flash8_server.exe"

if defined CUDA_PATH (
    if exist "%CUDA_PATH%\bin\x64" set "PATH=%CUDA_PATH%\bin\x64;%PATH%"
    if exist "%CUDA_PATH%\bin" set "PATH=%CUDA_PATH%\bin;%PATH%"
)

set "MODEL=%~1"
if "%MODEL%"=="" set "MODEL=%F8_MODEL%"
if "%MODEL%"=="" set "MODEL=%~dp0..\models\model.gguf"
if not exist "%MODEL%" (
    echo [flash8] Usage: scripts\flash8_server.bat ^<path\to\qwen4-35b-a3b.gguf^> [ctx=262144] [port=8080]
    echo [flash8] Model file not found: "%MODEL%"
    exit /b 1
)

set "CTX=%~2"
if "%CTX%"=="" set "CTX=262144"
set "PORT=%~3"
if "%PORT%"=="" set "PORT=8080"

"%EXE%" "%MODEL%" --ctx %CTX% --port %PORT% %F8_EXTRA%
