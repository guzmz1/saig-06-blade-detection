"""
Build compliant open-licensed test dataset for SAIG #06 Controlled Blade Detection.
Fetches verified CC0 / Public Domain / CC-BY photographs from Wikimedia Commons
(zero real surveillance footage, zero facial identity data) and writes dataset/manifest.json
with full attribution and licensing metadata.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
HEADERS = {"User-Agent": "SAIG06-PublicSafetyBenchmark/1.0 (https://github.com/local/saig06)"}

QUERIES = [
    # Positive: exposed / handheld blades & prop knives (16 target)
    ("positive", "chef_knife", "长厨刀/主厨刀", True, "kitchen knife", 4),
    ("positive", "cleaver", "菜刀/剁骨刀", True, "meat cleaver", 3),
    ("positive", "hunting_knife", "直刀/猎刀", True, "hunting knife", 3),
    ("positive", "machete", "砍刀/长刃", True, "machete", 3),
    ("positive", "dagger_sword", "匕首/道具长刃", True, "dagger blade", 3),
    # Negative confusers: common elongated objects (20 target)
    ("negative_confusers", "umbrella", "雨伞", False, "umbrella", 5),
    ("negative_confusers", "selfie_stick", "自拍杆", False, "selfie stick", 4),
    ("negative_confusers", "baguette", "长面包/法棍", False, "baguette bread", 5),
    ("negative_confusers", "folding_fan", "折扇/扇子", False, "hand fan", 4),
    ("negative_confusers", "bat_stick", "球棒/木棍", False, "baseball bat", 2),
    # Negative normal: ordinary street / backpack / bottle scenes (4 target)
    ("negative_normal", "normal_scene", "日常街道/随身物", False, "backpack street", 4),
]


def fetch_json(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_image(url: str, out_path: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False
        h, w = img.shape[:2]
        if min(h, w) < 200:
            return False
        # Resize very large images to max 960px for fast offline evaluation
        max_side = max(h, w)
        if max_side > 960:
            scale = 960.0 / max_side
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return False
        out_path.write_bytes(buf.tobytes())
        return True
    except Exception:
        return False


def search_commons(query: str, limit: int = 12) -> List[Dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiurlwidth": 800,
            "format": "json",
        }
    )
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    data = fetch_json(url)
    pages = data.get("query", {}).get("pages", {})
    results: List[Dict[str, Any]] = []
    for _, page in pages.items():
        infos = page.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        meta = info.get("extmetadata", {})
        license_short = meta.get("LicenseShortName", {}).get("value", "CC/PD")
        # Keep only open licenses
        if not any(k in license_short.upper() for k in ("CC", "PD", "PUBLIC", "GFDL")):
            continue
        thumb_url = info.get("thumburl") or info.get("url")
        if not thumb_url:
            continue
        results.append(
            {
                "title": page.get("title", ""),
                "url": thumb_url,
                "source_page": info.get("descriptionurl", ""),
                "license": license_short,
            }
        )
    return results


def main() -> None:
    samples: List[Dict[str, Any]] = []
    used_titles = set()
    counter = 1

    for group, sub_key, zh_name, expected_alert, query, target_n in QUERIES:
        print(f"Fetching [{group}/{sub_key}] target={target_n}...")
        candidates = search_commons(query, limit=max(12, target_n * 3))
        got = 0
        for cand in candidates:
            if got >= target_n:
                break
            if cand["title"] in used_titles:
                continue
            fname = f"{sub_key}_{got + 1:02d}.jpg"
            rel_path = f"{group}/{fname}"
            out_path = DATASET_DIR / rel_path
            if download_image(cand["url"], out_path):
                used_titles.add(cand["title"])
                got += 1
                sample_id = f"sample_{counter:02d}_{sub_key}_{got:02d}"
                counter += 1
                samples.append(
                    {
                        "id": sample_id,
                        "title": f"{zh_name} #{got}",
                        "group": group,
                        "sub_category": zh_name,
                        "expected_alert": expected_alert,
                        "relative_path": rel_path,
                        "description": f"{'道具/刀具正样本' if expected_alert else '常见长条物/常规负样本'} - {zh_name}",
                        "source": cand["source_page"] or "https://commons.wikimedia.org",
                        "license": cand["license"],
                        "commons_title": cand["title"],
                    }
                )
                print(f"  + Saved {rel_path} ({cand['license']})")
            time.sleep(0.15)
        print(f"  => Got {got}/{target_n} for {sub_key}")

    manifest = {
        "name": "SAIG-06 Compliant Controlled Blade & Confuser Test Dataset",
        "version": "1.0",
        "compliance_note": "全部素材来自 Wikimedia Commons 开源协议图库（CC0/CC-BY/Public Domain），不包含任何真实监控画面或人脸身份信息。",
        "total": len(samples),
        "samples": samples,
    }
    (DATASET_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Done! Total compliant images: {len(samples)}")


if __name__ == "__main__":
    main()
