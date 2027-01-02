@echo off
rem flash8 Windows build helper (auto-detects Visual Studio + CUDA Toolkit).
rem Usage: scripts\build.bat [configure|build|test|clean]
setlocal enabledelayedexpansion

set "BUILD_DIR=%~dp0..\build"
set "CUDA_ARCH=%F8_CUDA_ARCH%"
if "%CUDA_ARCH%"=="" set "CUDA_ARCH=89"

rem 1. Auto-detect Visual Studio installation via vswhere
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS_DIR="
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_DIR=%%i"
)
if not defined VS_DIR (
    echo [flash8] ERROR: Visual Studio with C++ x64 build tools not found.
    exit /b 1
)
call "%VS_DIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1

rem 2. Locate cmake, ninja, and nvcc (prefer PATH, fallback to VS bundled / CUDA_PATH)
set "CMAKE=cmake"
where cmake >nul 2>&1 || set "CMAKE=%VS_DIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "CTEST=ctest"
where ctest >nul 2>&1 || set "CTEST=%VS_DIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe"
set "NINJA=ninja"
where ninja >nul 2>&1 || set "NINJA=%VS_DIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"

set "NVCC="
for /f "usebackq tokens=*" %%i in (`where nvcc 2^>nul`) do if not defined NVCC set "NVCC=%%i"
if not defined NVCC if defined CUDA_PATH (
    if exist "%CUDA_PATH%\bin\nvcc.exe" set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
)
if not defined NVCC (
    echo [flash8] ERROR: nvcc not found. Install CUDA Toolkit and set CUDA_PATH.
    exit /b 1
)
if defined CUDA_PATH (
    if exist "%CUDA_PATH%\bin\x64" set "PATH=%CUDA_PATH%\bin\x64;%PATH%"
    if exist "%CUDA_PATH%\bin" set "PATH=%CUDA_PATH%\bin;%PATH%"
)

set "ARG=%~1"
if "%ARG%"=="" set "ARG=build"

if /i "%ARG%"=="configure" (
    "%CMAKE%" -S "%~dp0.." -B "%BUILD_DIR%" -G Ninja ^
        -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
        -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
        -DCMAKE_BUILD_TYPE=Release ^
        -DF8_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% ^
        -DCMAKE_CUDA_COMPILER="%NVCC%"
    exit /b %ERRORLEVEL%
)
if /i "%ARG%"=="build" (
    if not exist "%BUILD_DIR%\build.ninja" (
        "%CMAKE%" -S "%~dp0.." -B "%BUILD_DIR%" -G Ninja ^
            -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
            -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
            -DCMAKE_BUILD_TYPE=Release ^
            -DF8_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% ^
            -DCMAKE_CUDA_COMPILER="%NVCC%" || exit /b 1
    )
    "%CMAKE%" --build "%BUILD_DIR%" 2>&1
    exit /b %ERRORLEVEL%
)
if /i "%ARG%"=="test" (
    if not exist "%BUILD_DIR%\build.ninja" (
        "%CMAKE%" -S "%~dp0.." -B "%BUILD_DIR%" -G Ninja ^
            -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
            -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
            -DCMAKE_BUILD_TYPE=Release ^
            -DF8_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% ^
            -DCMAKE_CUDA_COMPILER="%NVCC%" || exit /b 1
    )
    "%CMAKE%" --build "%BUILD_DIR%" || exit /b 1
    "%CTEST%" --test-dir "%BUILD_DIR%" --output-on-failure || exit /b 1
    exit /b 0
)
if /i "%ARG%"=="clean" (
    if exist "%BUILD_DIR%" rmdir /s /q "%BUILD_DIR%"
    exit /b 0
)
echo Usage: scripts\build.bat [configure^|build^|test^|clean]
exit /b 1
