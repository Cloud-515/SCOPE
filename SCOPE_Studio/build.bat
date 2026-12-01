@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

python "%~dp0build.py" %*
if errorlevel 1 goto :err

echo.
echo 构建完成：dist\SCOPE_Studio.exe
pause
exit /b 0

:err
echo.
echo 构建失败，请查看上面的输出。
pause
exit /b 1
