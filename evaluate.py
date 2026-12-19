"""
Offline evaluation benchmark for SAIG #06 Controlled Blade Detection System.
Computes Recall (target >= 80%), Confuser False Positive Rate (target <= 5%),
and Single-Image CPU Latency (target <= 1000ms), saving results/eval_report.json.
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from backend.database import DEFAULT_SETTINGS
from backend.detector import detector_engine

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
RESULTS_DIR = BASE_DIR / "results"


def run_evaluation() -> Dict[str, Any]:
    manifest_path = DATASET_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples: List[Dict[str, Any]] = manifest.get("samples", [])
    if not samples:
        raise ValueError("No samples found in dataset/manifest.json")

    detector_engine.load()

    per_image: List[Dict[str, Any]] = []
    latencies: List[float] = []
    tp = fn = fp_confuser = tn_confuser = fp_normal = tn_normal = 0
    by_subcat: Dict[str, Dict[str, int]] = {}

    for s in samples:
        img_path = DATASET_DIR / s["relative_path"]
        if not img_path.exists():
            continue

        res = detector_engine.detect_image(img_path, settings=DEFAULT_SETTINGS, save_artifacts=False)
        predicted_alert = res["alert_count"] > 0
        expected_alert = bool(s["expected_alert"])
        group = s["group"]
        subcat = s.get("sub_category", group)
        latencies.append(res["inference_ms"])

        bucket = by_subcat.setdefault(subcat, {"total": 0, "correct": 0, "alerted": 0, "suppressed": 0})
        bucket["total"] += 1
        if predicted_alert:
            bucket["alerted"] += 1
        if res["suppressed_count"] > 0:
            bucket["suppressed"] += 1

        correct = predicted_alert == expected_alert
        if correct:
            bucket["correct"] += 1

        if expected_alert:
            if predicted_alert:
                tp += 1
            else:
                fn += 1
        elif group == "negative_confusers":
            if predicted_alert:
                fp_confuser += 1
            else:
                tn_confuser += 1
        else:
            if predicted_alert:
                fp_normal += 1
            else:
                tn_normal += 1

        top_item = res["items"][0] if res["items"] else None
        per_image.append(
            {
                "id": s["id"],
                "title": s["title"],
                "group": group,
                "sub_category": subcat,
                "expected_alert": expected_alert,
                "predicted_alert": predicted_alert,
                "correct": correct,
                "alert_count": res["alert_count"],
                "suppressed_count": res["suppressed_count"],
                "inference_ms": res["inference_ms"],
                "top_label": top_item["label"] if top_item else "无异常目标",
                "top_confidence": top_item["confidence"] if top_item else 0.0,
                "top_reason": top_item["reason"] if top_item else "",
            }
        )

    total_pos = tp + fn
    total_conf = fp_confuser + tn_confuser
    total_norm = fp_normal + tn_normal
    total_fp = fp_confuser + fp_normal

    recall = round((tp / total_pos) * 100.0, 2) if total_pos else 0.0
    confuser_fpr = round((fp_confuser / total_conf) * 100.0, 2) if total_conf else 0.0
    normal_fpr = round((fp_normal / total_norm) * 100.0, 2) if total_norm else 0.0
    precision = round((tp / (tp + total_fp)) * 100.0, 2) if (tp + total_fp) else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 2) if (precision + recall) else 0.0

    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))
    avg_ms = round(statistics.mean(latencies), 1) if latencies else 0.0
    median_ms = round(statistics.median(latencies), 1) if latencies else 0.0
    p95_ms = round(sorted_lat[p95_idx], 1) if sorted_lat else 0.0
    max_ms = round(max(latencies), 1) if latencies else 0.0

    report = {
        "generated_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": manifest.get("name", ""),
        "models": {
            "stage1": "Ultralytics YOLOv11n (local CPU)",
            "stage2": "OpenCLIP ViT-B/32 (local CPU)",
        },
        "thresholds": DEFAULT_SETTINGS,
        "summary": {
            "total_images": len(per_image),
            "positive_total": total_pos,
            "positive_tp": tp,
            "positive_fn": fn,
            "recall_pct": recall,
            "confuser_total": total_conf,
            "confuser_fp": fp_confuser,
            "confuser_tn": tn_confuser,
            "confuser_fpr_pct": confuser_fpr,
            "normal_total": total_norm,
            "normal_fp": fp_normal,
            "normal_fpr_pct": normal_fpr,
            "precision_pct": precision,
            "f1_pct": f1,
            "avg_inference_ms": avg_ms,
            "median_inference_ms": median_ms,
            "p95_inference_ms": p95_ms,
            "max_inference_ms": max_ms,
            "pass_recall_80": recall >= 80.0,
            "pass_confuser_fpr_5": confuser_fpr <= 5.0,
            "pass_latency_1000ms": avg_ms <= 1000.0 and p95_ms <= 1000.0,
        },
        "by_sub_category": by_subcat,
        "details": per_image,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "eval_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_evaluation()
    s = rep["summary"]
    print("=" * 64)
    print("SAIG #06 管制刀具类物品识别 — 本地离线自测评估报告")
    print("=" * 64)
    print(f"样本总数         : {s['total_images']} (刀具正样本 {s['positive_total']} / 长条干扰物 {s['confuser_total']} / 常规负样本 {s['normal_total']})")
    print(f"刀具召回率       : {s['recall_pct']:.2f}% ({s['positive_tp']}/{s['positive_total']})  [达标 >= 80%: {'PASS' if s['pass_recall_80'] else 'FAIL'}]")
    print(f"长条物误报率     : {s['confuser_fpr_pct']:.2f}% ({s['confuser_fp']}/{s['confuser_total']})  [达标 <= 5%: {'PASS' if s['pass_confuser_fpr_5'] else 'FAIL'}]")
    print(f"常规负样本误报率 : {s['normal_fpr_pct']:.2f}% ({s['normal_fp']}/{s['normal_total']})")
    print(f"精确率 / F1      : {s['precision_pct']:.2f}% / {s['f1_pct']:.2f}%")
    print(f"单张推理耗时(CPU): 平均 {s['avg_inference_ms']} ms | 中位 {s['median_inference_ms']} ms | P95 {s['p95_inference_ms']} ms | 最大 {s['max_inference_ms']} ms  [达标 <= 1000ms: {'PASS' if s['pass_latency_1000ms'] else 'FAIL'}]")
    print("=" * 64)
    for row in rep["details"]:
        if not row["correct"]:
            print(f"[MISS] {row['id']} ({row['sub_category']}): exp={row['expected_alert']} pred={row['predicted_alert']} top={row['top_label']} ({row['top_confidence']}) {row['top_reason']}")
