@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

echo ============================================
echo  1/2  构建 SCOPE_Studio（配置台）
echo ============================================
python SCOPE_Studio\build.py
if errorlevel 1 goto :err

echo.
echo ============================================
echo  2/2  构建 SCOPE_App（主程序 GUI）
echo ============================================
python SCOPE_App\build.py
if errorlevel 1 goto :err

echo.
echo 全部完成：
echo   SCOPE_Studio\dist\SCOPE_Studio.exe
echo   SCOPE_App\dist\SCOPE_App.exe
pause
exit /b 0

:err
echo.
echo 构建失败，请查看上面的输出。
pause
exit /b 1
