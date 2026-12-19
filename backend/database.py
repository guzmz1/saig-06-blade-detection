"""
SQLite database layer for #06 Controlled Blade Detection & Human-in-the-Loop Review System.
Persists detection runs, alert items (with crop zoom paths), suppressed confusers,
manual review audit logs, and threshold settings in data/app.db.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "app.db"

DEFAULT_SETTINGS: Dict[str, Any] = {
    "detection_threshold": 0.52,
    "clip_margin_threshold": 0.01,
    "suppress_confuser_threshold": 0.35,
    "enable_geometry_filter": True,
    "enable_person_context": True,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                annotated_path TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                inference_ms REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'clear',
                alert_count INTEGER NOT NULL DEFAULT 0,
                suppressed_count INTEGER NOT NULL DEFAULT 0,
                max_confidence REAL NOT NULL DEFAULT 0.0,
                source_type TEXT NOT NULL DEFAULT 'upload',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alert_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id INTEGER NOT NULL,
                item_type TEXT NOT NULL,
                label TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL,
                yolo_confidence REAL NOT NULL DEFAULT 0.0,
                clip_blade_score REAL NOT NULL DEFAULT 0.0,
                clip_confuser_score REAL NOT NULL DEFAULT 0.0,
                confuser_label TEXT DEFAULT '',
                bbox_x1 INTEGER NOT NULL,
                bbox_y1 INTEGER NOT NULL,
                bbox_x2 INTEGER NOT NULL,
                bbox_y2 INTEGER NOT NULL,
                crop_path TEXT NOT NULL,
                aspect_ratio REAL NOT NULL DEFAULT 1.0,
                near_person INTEGER NOT NULL DEFAULT 0,
                reason TEXT NOT NULL DEFAULT '',
                review_status TEXT NOT NULL DEFAULT 'pending',
                review_note TEXT NOT NULL DEFAULT '',
                reviewed_at TEXT DEFAULT NULL,
                FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS review_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id INTEGER NOT NULL,
                detection_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                prev_status TEXT NOT NULL,
                new_status TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (alert_id) REFERENCES alert_items(id) ON DELETE CASCADE,
                FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_detections_created ON detections(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_alerts_detection ON alert_items(detection_id);
            CREATE INDEX IF NOT EXISTS idx_alerts_review ON alert_items(item_type, review_status);
            CREATE INDEX IF NOT EXISTS idx_review_logs_created ON review_logs(created_at DESC);
            """
        )

        now = utc_now_iso()
        for k, v in DEFAULT_SETTINGS.items():
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                (k, str(v), now),
            )


def get_settings() -> Dict[str, Any]:
    with get_db() as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
    raw = {r["key"]: r["value"] for r in rows}
    return {
        "detection_threshold": float(raw.get("detection_threshold", DEFAULT_SETTINGS["detection_threshold"])),
        "clip_margin_threshold": float(raw.get("clip_margin_threshold", DEFAULT_SETTINGS["clip_margin_threshold"])),
        "suppress_confuser_threshold": float(
            raw.get("suppress_confuser_threshold", DEFAULT_SETTINGS["suppress_confuser_threshold"])
        ),
        "enable_geometry_filter": str(
            raw.get("enable_geometry_filter", DEFAULT_SETTINGS["enable_geometry_filter"])
        ).lower()
        in ("true", "1", "yes"),
        "enable_person_context": str(
            raw.get("enable_person_context", DEFAULT_SETTINGS["enable_person_context"])
        ).lower()
        in ("true", "1", "yes"),
    }


def update_settings(payload: Dict[str, Any]) -> Dict[str, Any]:
    now = utc_now_iso()
    with get_db() as conn:
        for key in DEFAULT_SETTINGS:
            if key in payload and payload[key] is not None:
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
                    """,
                    (key, str(payload[key]), now),
                )
    return get_settings()


def save_detection(
    filename: str,
    image_path: str,
    annotated_path: str,
    width: int,
    height: int,
    inference_ms: float,
    source_type: str,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    alerts = [i for i in items if i["item_type"] == "alert"]
    suppressed = [i for i in items if i["item_type"] == "suppressed"]
    alert_count = len(alerts)
    suppressed_count = len(suppressed)
    max_conf = max((float(i["confidence"]) for i in alerts), default=0.0)
    if alert_count > 0:
        status = "alert"
    elif suppressed_count > 0:
        status = "suppressed"
    else:
        status = "clear"

    now = utc_now_iso()
    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO detections (
                filename, image_path, annotated_path, width, height,
                inference_ms, status, alert_count, suppressed_count,
                max_confidence, source_type, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                image_path,
                annotated_path,
                width,
                height,
                round(float(inference_ms), 2),
                status,
                alert_count,
                suppressed_count,
                round(max_conf, 4),
                source_type,
                now,
            ),
        )
        detection_id = int(cur.lastrowid)
        for item in items:
            conn.execute(
                """
                INSERT INTO alert_items (
                    detection_id, item_type, label, category, confidence,
                    yolo_confidence, clip_blade_score, clip_confuser_score, confuser_label,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, crop_path,
                    aspect_ratio, near_person, reason, review_status, review_note, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detection_id,
                    item["item_type"],
                    item["label"],
                    item["category"],
                    round(float(item["confidence"]), 4),
                    round(float(item.get("yolo_confidence", 0.0)), 4),
                    round(float(item.get("clip_blade_score", 0.0)), 4),
                    round(float(item.get("clip_confuser_score", 0.0)), 4),
                    item.get("confuser_label", ""),
                    int(item["bbox"][0]),
                    int(item["bbox"][1]),
                    int(item["bbox"][2]),
                    int(item["bbox"][3]),
                    item["crop_path"],
                    round(float(item.get("aspect_ratio", 1.0)), 2),
                    1 if item.get("near_person") else 0,
                    item.get("reason", ""),
                    "pending" if item["item_type"] == "alert" else "auto_filtered",
                    "",
                    None,
                ),
            )

    return get_detection_by_id(detection_id)  # type: ignore[return-value]


def _serialize_item(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "detection_id": row["detection_id"],
        "item_type": row["item_type"],
        "label": row["label"],
        "category": row["category"],
        "confidence": row["confidence"],
        "yolo_confidence": row["yolo_confidence"],
        "clip_blade_score": row["clip_blade_score"],
        "clip_confuser_score": row["clip_confuser_score"],
        "confuser_label": row["confuser_label"],
        "bbox": [row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"]],
        "crop_url": row["crop_path"],
        "aspect_ratio": row["aspect_ratio"],
        "near_person": bool(row["near_person"]),
        "reason": row["reason"],
        "review_status": row["review_status"],
        "review_note": row["review_note"],
        "reviewed_at": row["reviewed_at"],
    }


def get_detection_by_id(detection_id: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM detections WHERE id = ?", (detection_id,)).fetchone()
        if not row:
            return None
        item_rows = conn.execute(
            "SELECT * FROM alert_items WHERE detection_id = ? ORDER BY item_type ASC, confidence DESC",
            (detection_id,),
        ).fetchall()
        log_rows = conn.execute(
            "SELECT * FROM review_logs WHERE detection_id = ? ORDER BY id DESC LIMIT 50",
            (detection_id,),
        ).fetchall()

    items = [_serialize_item(r) for r in item_rows]
    alerts = [i for i in items if i["item_type"] == "alert"]
    suppressed = [i for i in items if i["item_type"] == "suppressed"]
    return {
        "id": row["id"],
        "filename": row["filename"],
        "image_url": row["image_path"],
        "annotated_url": row["annotated_path"],
        "width": row["width"],
        "height": row["height"],
        "inference_ms": row["inference_ms"],
        "status": row["status"],
        "alert_count": row["alert_count"],
        "suppressed_count": row["suppressed_count"],
        "max_confidence": row["max_confidence"],
        "source_type": row["source_type"],
        "created_at": row["created_at"],
        "alerts": alerts,
        "suppressed": suppressed,
        "review_logs": [dict(r) for r in log_rows],
    }


def list_detections(
    filter_mode: str = "all",
    limit: int = 40,
    offset: int = 0,
) -> Dict[str, Any]:
    where = ""
    if filter_mode == "alert":
        where = "WHERE d.alert_count > 0"
    elif filter_mode == "suppressed":
        where = "WHERE d.alert_count = 0 AND d.suppressed_count > 0"
    elif filter_mode == "pending":
        where = "WHERE EXISTS (SELECT 1 FROM alert_items a WHERE a.detection_id = d.id AND a.item_type = 'alert' AND a.review_status = 'pending')"

    with get_db() as conn:
        total = conn.execute(f"SELECT COUNT(*) AS c FROM detections d {where}").fetchone()["c"]
        rows = conn.execute(
            f"""
            SELECT d.*,
                (SELECT COUNT(*) FROM alert_items a WHERE a.detection_id = d.id AND a.item_type = 'alert' AND a.review_status = 'pending') AS pending_count
            FROM detections d
            {where}
            ORDER BY d.id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()

    records = []
    for r in rows:
        records.append(
            {
                "id": r["id"],
                "filename": r["filename"],
                "image_url": r["image_path"],
                "annotated_url": r["annotated_path"],
                "width": r["width"],
                "height": r["height"],
                "inference_ms": r["inference_ms"],
                "status": r["status"],
                "alert_count": r["alert_count"],
                "suppressed_count": r["suppressed_count"],
                "max_confidence": r["max_confidence"],
                "source_type": r["source_type"],
                "created_at": r["created_at"],
                "pending_count": r["pending_count"],
            }
        )
    return {"total": total, "items": records}


def review_alert_item(alert_id: int, new_status: str, note: str = "") -> Optional[Dict[str, Any]]:
    now = utc_now_iso()
    with get_db() as conn:
        row = conn.execute("SELECT * FROM alert_items WHERE id = ?", (alert_id,)).fetchone()
        if not row:
            return None
        prev_status = row["review_status"]
        conn.execute(
            """
            UPDATE alert_items
            SET review_status = ?, review_note = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (new_status, note.strip(), now, alert_id),
        )
        conn.execute(
            """
            INSERT INTO review_logs (alert_id, detection_id, action, prev_status, new_status, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (alert_id, row["detection_id"], new_status, prev_status, new_status, note.strip(), now),
        )
        updated = conn.execute("SELECT * FROM alert_items WHERE id = ?", (alert_id,)).fetchone()
    return _serialize_item(updated)


def delete_detection(detection_id: int) -> bool:
    with get_db() as conn:
        cur = conn.execute("DELETE FROM detections WHERE id = ?", (detection_id,))
        return cur.rowcount > 0


def list_review_logs(limit: int = 30) -> List[Dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT l.*, d.filename, a.label, a.confidence
            FROM review_logs l
            JOIN detections d ON d.id = l.detection_id
            JOIN alert_items a ON a.id = l.alert_id
            ORDER BY l.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_dashboard_stats() -> Dict[str, Any]:
    with get_db() as conn:
        d = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(alert_count), 0) AS total_alerts,
                COALESCE(SUM(suppressed_count), 0) AS total_suppressed,
                COALESCE(AVG(inference_ms), 0.0) AS avg_inference_ms
            FROM detections
            """
        ).fetchone()
        a = conn.execute(
            """
            SELECT
                SUM(CASE WHEN item_type='alert' AND review_status='pending' THEN 1 ELSE 0 END) AS pending_reviews,
                SUM(CASE WHEN item_type='alert' AND review_status='confirmed' THEN 1 ELSE 0 END) AS confirmed_reviews,
                SUM(CASE WHEN item_type='alert' AND review_status='false_positive' THEN 1 ELSE 0 END) AS false_positive_reviews,
                SUM(CASE WHEN item_type='alert' AND review_status='handled' THEN 1 ELSE 0 END) AS handled_reviews
            FROM alert_items
            """
        ).fetchone()

    return {
        "total_scans": int(d["total_scans"] or 0),
        "total_alerts": int(d["total_alerts"] or 0),
        "total_suppressed": int(d["total_suppressed"] or 0),
        "avg_inference_ms": round(float(d["avg_inference_ms"] or 0.0), 1),
        "pending_reviews": int(a["pending_reviews"] or 0),
        "confirmed_reviews": int(a["confirmed_reviews"] or 0),
        "false_positive_reviews": int(a["false_positive_reviews"] or 0),
        "handled_reviews": int(a["handled_reviews"] or 0),
    }
