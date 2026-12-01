@echo off
chcp 65001 > nul
rem ============================================================
rem  SCOPE 演示脚本：生成带叠加层的工序识别演示视频
rem  用法：run_demo.bat [输出文件]  （默认 out\scope_demo.mp4）
rem ============================================================
setlocal
set OUT=%1
if "%OUT%"=="" set OUT=out\scope_demo.mp4

echo === 1/2 生成/刷新 ROI 配置 ===
python tools\build_roi.py || goto :err

echo.
echo === 2/2 处理全片并导出演示视频 ===
python main.py --out "%OUT%" --log-csv out\signals_demo.csv || goto :err

echo.
echo 完成：%OUT%
echo 逐帧信号：out\signals_demo.csv（可用 python tools\show_signals.py 查看）
goto :eof

:err
echo.
echo 执行失败，请检查上方错误信息。
exit /b 1
