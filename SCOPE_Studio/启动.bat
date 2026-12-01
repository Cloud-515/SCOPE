@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

if not exist "dist\SCOPE_Studio.exe" (
    echo 还没有 exe，先用同一套构建脚本打包……
    python build.py
    if errorlevel 1 (
        echo 构建失败。
        pause
        exit /b 1
    )
)

start "" "dist\SCOPE_Studio.exe" %*
