@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo  SAIG #06 管制刀具类物品识别与人工复核平台 (离线启动)
echo ========================================================

if not exist "models\yolo11n.pt" (
    echo [错误] 缺少离线模型 models\yolo11n.pt
    pause
    exit /b 1
)
if not exist "models\vit_b_32_local.pt" (
    echo [错误] 缺少离线模型 models\vit_b_32_local.pt
    pause
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo [信息] 未检测到前端构建产物，正在构建 frontend...
    pushd frontend
    call npm.cmd install
    call npm.cmd run build
    popd
)

echo [信息] 正在启动本地离线服务 http://127.0.0.1:8006 ...
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8006
pause
