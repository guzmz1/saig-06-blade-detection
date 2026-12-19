"""
FastAPI backend for SAIG #06 Controlled Blade Detection & Human-in-the-Loop Review System.
Default port: 8006. 100% local offline execution.
"""

from __future__ import annotations

import json
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.database import (
    DATA_DIR,
    delete_detection,
    get_dashboard_stats,
    get_detection_by_id,
    get_settings,
    init_db,
    list_detections,
    list_review_logs,
    review_alert_item,
    save_detection,
    update_settings,
)
from backend.detector import detector_engine
from backend.schemas import ReviewRequest, SettingsUpdateRequest

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = DATA_DIR / "uploads"
CROPS_DIR = DATA_DIR / "crops"
ANNOTATED_DIR = DATA_DIR / "annotated"
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for d in (UPLOADS_DIR, CROPS_DIR, ANNOTATED_DIR):
        d.mkdir(parents=True, exist_ok=True)
    init_db()
    detector_engine.load()
    yield


app = FastAPI(
    title="管制刀具类物品识别与人工复核系统 (#06)",
    description="本地离线两阶段视觉识别（YOLOv11n + OpenCLIP ViT-B/32），输出置信度与局部放大图提示，进入人工复核闭环。",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount media directories
for d in (UPLOADS_DIR, CROPS_DIR, ANNOTATED_DIR, DATASET_DIR):
    d.mkdir(parents=True, exist_ok=True)

app.mount("/media/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="media_uploads")
app.mount("/media/crops", StaticFiles(directory=str(CROPS_DIR)), name="media_crops")
app.mount("/media/annotated", StaticFiles(directory=str(ANNOTATED_DIR)), name="media_annotated")
app.mount("/media/dataset", StaticFiles(directory=str(DATASET_DIR)), name="media_dataset")


def _load_sample_manifest() -> List[Dict[str, Any]]:
    manifest_path = DATASET_DIR / "manifest.json"
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data.get("samples", [])
    except Exception:
        return []


def _process_image_file(file_path: Path, display_name: str, source_type: str) -> Dict[str, Any]:
    ext = file_path.suffix.lower() if file_path.suffix else ".jpg"
    stored_name = f"{uuid.uuid4().hex[:12]}{ext}"
    stored_path = UPLOADS_DIR / stored_name
    shutil.copy2(file_path, stored_path)

    settings = get_settings()
    result = detector_engine.detect_image(stored_path, settings=settings, save_artifacts=True)
    record = save_detection(
        filename=display_name,
        image_path=f"/media/uploads/{stored_name}",
        annotated_path=result["annotated_path"],
        width=result["width"],
        height=result["height"],
        inference_ms=result["inference_ms"],
        source_type=source_type,
        items=result["items"],
    )
    return record


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "offline_mode": True,
        "face_recognition_enabled": False,
        "auto_enforcement_enabled": False,
        "model_loaded": detector_engine.loaded,
        "model_load_ms": detector_engine.load_ms,
        "models": {
            "stage1": "Ultralytics YOLOv11n (local offline)",
            "stage2": "OpenCLIP ViT-B/32 (local offline)",
        },
        "device": detector_engine.device,
    }


@app.get("/api/stats")
def stats_overview() -> Dict[str, Any]:
    return get_dashboard_stats()


@app.get("/api/settings")
def read_settings() -> Dict[str, Any]:
    return get_settings()


@app.put("/api/settings")
def write_settings(payload: SettingsUpdateRequest) -> Dict[str, Any]:
    return update_settings(payload.model_dump(exclude_none=True))


@app.get("/api/samples")
def list_demo_samples() -> Dict[str, Any]:
    samples = _load_sample_manifest()
    enriched = []
    for s in samples:
        rel = s.get("relative_path", "")
        full = DATASET_DIR / rel
        if full.exists():
            enriched.append(
                {
                    "id": s["id"],
                    "title": s["title"],
                    "group": s["group"],
                    "sub_category": s.get("sub_category", ""),
                    "expected_alert": bool(s.get("expected_alert", False)),
                    "description": s.get("description", ""),
                    "image_url": f"/media/dataset/{rel.replace(chr(92), '/')}",
                }
            )
    return {"total": len(enriched), "samples": enriched}


@app.post("/api/detect/sample/{sample_id}")
def detect_sample(sample_id: str) -> Dict[str, Any]:
    samples = _load_sample_manifest()
    match = next((s for s in samples if s["id"] == sample_id), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"示例图片不存在: {sample_id}")
    full_path = DATASET_DIR / match["relative_path"]
    if not full_path.exists():
        raise HTTPException(status_code=404, detail=f"示例文件缺失: {match['relative_path']}")
    return _process_image_file(full_path, display_name=f"[示例] {match['title']}", source_type="sample")


@app.post("/api/detect/single")
async def detect_single_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    orig_name = file.filename or "upload.jpg"
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="仅支持 JPG / PNG / WEBP / BMP 格式图片")

    temp_name = f"tmp_{uuid.uuid4().hex[:12]}{ext}"
    temp_path = UPLOADS_DIR / temp_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传图片为空")
    temp_path.write_bytes(content)

    try:
        record = _process_image_file(temp_path, display_name=orig_name, source_type="upload")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        temp_path.unlink(missing_ok=True)
    return record


@app.post("/api/detect/batch")
async def detect_batch_images(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="请至少选择一张图片")
    if len(files) > 30:
        raise HTTPException(status_code=400, detail="单次批量检测最多支持 30 张图片")

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    for f in files:
        orig_name = f.filename or "batch_item.jpg"
        ext = Path(orig_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            errors.append({"filename": orig_name, "error": "不支持的图片格式"})
            continue
        temp_path = UPLOADS_DIR / f"tmp_{uuid.uuid4().hex[:12]}{ext}"
        try:
            data = await f.read()
            if not data:
                errors.append({"filename": orig_name, "error": "空文件"})
                continue
            temp_path.write_bytes(data)
            rec = _process_image_file(temp_path, display_name=orig_name, source_type="batch")
            results.append(rec)
        except Exception as exc:
            errors.append({"filename": orig_name, "error": str(exc)})
        finally:
            temp_path.unlink(missing_ok=True)

    total_alerts = sum(r["alert_count"] for r in results)
    total_suppressed = sum(r["suppressed_count"] for r in results)
    avg_ms = round(sum(r["inference_ms"] for r in results) / max(1, len(results)), 1)
    return {
        "processed_count": len(results),
        "error_count": len(errors),
        "total_alerts": total_alerts,
        "total_suppressed": total_suppressed,
        "avg_inference_ms": avg_ms,
        "results": results,
        "errors": errors,
    }


@app.get("/api/detections")
def api_list_detections(
    filter_mode: str = Query(default="all", pattern="^(all|alert|suppressed|pending)$"),
    limit: int = Query(default=40, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    return list_detections(filter_mode=filter_mode, limit=limit, offset=offset)


@app.get("/api/detections/{detection_id}")
def api_get_detection(detection_id: int) -> Dict[str, Any]:
    rec = get_detection_by_id(detection_id)
    if not rec:
        raise HTTPException(status_code=404, detail="检测记录不存在")
    return rec


@app.delete("/api/detections/{detection_id}")
def api_delete_detection(detection_id: int) -> Dict[str, Any]:
    ok = delete_detection(detection_id)
    if not ok:
        raise HTTPException(status_code=404, detail="检测记录不存在")
    return {"deleted": True, "id": detection_id}


@app.post("/api/alerts/{alert_id}/review")
def api_review_alert(alert_id: int, payload: ReviewRequest) -> Dict[str, Any]:
    updated = review_alert_item(alert_id, new_status=payload.status, note=payload.note)
    if not updated:
        raise HTTPException(status_code=404, detail="提示记录不存在")
    return updated


@app.get("/api/review-logs")
def api_review_logs(limit: int = Query(default=30, ge=1, le=100)) -> Dict[str, Any]:
    return {"items": list_review_logs(limit=limit)}


@app.get("/api/eval-report")
def api_eval_report() -> Dict[str, Any]:
    report_path = RESULTS_DIR / "eval_report.json"
    if not report_path.exists():
        return {"available": False}
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        return {"available": True, **data}
    except Exception:
        return {"available": False}


# Serve built frontend SPA when frontend/dist exists
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("media/"):
            raise HTTPException(status_code=404, detail="Not Found")
        target = FRONTEND_DIST / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(str(target))
        index_html = FRONTEND_DIST / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html))
        raise HTTPException(status_code=404, detail="Frontend build not found")
