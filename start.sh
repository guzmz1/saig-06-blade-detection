#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "========================================================"
echo " SAIG #06 管制刀具类物品识别与人工复核平台 (离线启动)"
echo "========================================================"

if [[ ! -f "models/yolo11n.pt" || ! -f "models/vit_b_32_local.pt" ]]; then
  echo "[错误] 缺少本地离线模型权重 (models/yolo11n.pt 或 models/vit_b_32_local.pt)"
  exit 1
fi

if [[ ! -f "frontend/dist/index.html" ]]; then
  echo "[信息] 正在构建前端..."
  (cd frontend && npm install && npm run build)
fi

echo "[信息] 启动离线服务 http://0.0.0.0:8006 ..."
exec python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8006
