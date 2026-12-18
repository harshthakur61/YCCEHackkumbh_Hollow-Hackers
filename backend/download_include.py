"""Resumable Zenodo downloader + MD5 verifier for AI4Bharat INCLUDE (record 4010759)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
INCLUDE_DIR = ROOT_DIR / "backend" / "data" / "include"
ZIPS_DIR = INCLUDE_DIR / "_zips"
MARKERS_DIR = INCLUDE_DIR / "_markers"
SPLITS_DIR = INCLUDE_DIR / "splits"
LABEL_MAPS_DIR = INCLUDE_DIR / "label_maps"

ZENODO_API_URL = "https://zenodo.org/api/records/4010759"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/AI4Bharat/INCLUDE/master"

SPLIT_FILES = [
    "train_test_paths/include_train.txt",
    "train_test_paths/include_val.txt",
    "train_test_paths/include_test.txt",
    "train_test_paths/include50_train.txt",
    "train_test_paths/include50_val.txt",
    "train_test_paths/include50_test.txt",
]

LABEL_MAP_FILES = [
    "label_maps/label_map.json",
    "label_maps/label_map_include.json",
    "label_maps/label_map_include50.json",
]


def curl_download(
    url: str,
    dest: Path,
    resume: bool = True,
    expected_size: int = 0,
    max_attempts: int = 8,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_attempts + 1):
        if dest.exists() and expected_size > 0 and dest.stat().st_size >= expected_size:
            dest.unlink()

        use_resume = resume and dest.exists() and dest.stat().st_size > 0
        cmd = ["curl", "-fsSL", "--retry", "3", "--retry-delay", "3", "--http1.1"]
        if use_resume:
            cmd.extend(["-C", "-"])
        cmd.extend(["-o", str(dest), url])
        res = subprocess.run(cmd)
        if res.returncode == 60:
            cmd_k = ["curl", "-fsSLk", "--retry", "3", "--retry-delay", "3", "--http1.1"]
            if use_resume:
                cmd_k.extend(["-C", "-"])
            cmd_k.extend(["-o", str(dest), url])
            res = subprocess.run(cmd_k)

        if res.returncode == 0:
            if expected_size > 0 and dest.stat().st_size != expected_size:
                print(
                    f"  [size mismatch] got {dest.stat().st_size} vs expected {expected_size}, restarting fresh...",
                    flush=True,
                )
                dest.unlink(missing_ok=True)
                continue
            return

        if res.returncode in (18, 28, 33, 35, 52, 56) and attempt < max_attempts:
            print(f"  [retry {attempt}/{max_attempts}] curl exited {res.returncode}, retrying...", flush=True)
            if res.returncode == 33:  # HTTP server doesn't support byte ranges
                dest.unlink(missing_ok=True)
            continue
        raise subprocess.CalledProcessError(res.returncode, cmd)


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_official_splits() -> None:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_MAPS_DIR.mkdir(parents=True, exist_ok=True)
    for rel in SPLIT_FILES:
        out = SPLITS_DIR / Path(rel).name
        if not out.exists():
            curl_download(f"{GITHUB_RAW_BASE}/{rel}", out, resume=False)
            print(f"[splits] Downloaded {out.name}", flush=True)
    for rel in LABEL_MAP_FILES:
        out = LABEL_MAPS_DIR / Path(rel).name
        if not out.exists():
            curl_download(f"{GITHUB_RAW_BASE}/{rel}", out, resume=False)
            print(f"[label_maps] Downloaded {out.name}", flush=True)


def verify_dataset_summary() -> None:
    videos = [
        p
        for p in INCLUDE_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (".mov", ".mp4")
        and "_zips" not in p.parts
    ]
    cat_counts: dict[str, int] = {}
    for v in videos:
        rel = v.relative_to(INCLUDE_DIR)
        cat = rel.parts[0] if len(rel.parts) > 1 else "root"
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    print("\n=== INCLUDE Dataset Verification ===", flush=True)
    print(f"Total video files (.MOV/.mp4): {len(videos)} (expected ~4292)", flush=True)
    for cat, cnt in sorted(cat_counts.items()):
        print(f"  {cat}: {cnt}", flush=True)

    for split_name in ("include50_train.txt", "include50_val.txt", "include50_test.txt",
                       "include_train.txt", "include_val.txt", "include_test.txt"):
        sp = SPLITS_DIR / split_name
        if sp.exists():
            lines = [ln.strip() for ln in sp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            print(f"  {split_name}: {len(lines)} entries", flush=True)


_EXTRACT_LOCK = threading.Lock()


def process_part(
    idx: int,
    total: int,
    key: str,
    url: str,
    expected_md5: str,
    size_bytes: int,
) -> None:
    marker = MARKERS_DIR / f"{key}.done"
    if marker.exists():
        print(f"[{idx}/{total}] SKIP {key} (.done exists)", flush=True)
        return

    zip_path = ZIPS_DIR / key
    print(
        f"[{idx}/{total}] Downloading {key} ({size_bytes / (1024**3):.2f} GB)...",
        flush=True,
    )
    curl_download(url, zip_path, resume=True, expected_size=size_bytes)

    if expected_md5:
        actual_md5 = compute_md5(zip_path)
        if actual_md5 != expected_md5:
            print(
                f"  [WARN] MD5 mismatch for {key} ({actual_md5} != {expected_md5}), re-downloading fresh once...",
                flush=True,
            )
            zip_path.unlink(missing_ok=True)
            curl_download(url, zip_path, resume=False, expected_size=size_bytes)
            actual_md5 = compute_md5(zip_path)
            if actual_md5 != expected_md5:
                raise RuntimeError(
                    f"MD5 mismatch for {key}: expected {expected_md5}, got {actual_md5}"
                )
        print(f"  [{idx}/{total}] MD5 verified ({key}): {actual_md5}", flush=True)

    print(f"  [{idx}/{total}] Extracting {key} -> {INCLUDE_DIR}...", flush=True)
    with _EXTRACT_LOCK:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(INCLUDE_DIR)

    zip_path.unlink(missing_ok=True)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"  [{idx}/{total}] Done {key} (zip removed).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel resumable INCLUDE downloader")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    INCLUDE_DIR.mkdir(parents=True, exist_ok=True)
    ZIPS_DIR.mkdir(parents=True, exist_ok=True)
    MARKERS_DIR.mkdir(parents=True, exist_ok=True)

    fetch_official_splits()

    meta_path = ROOT_DIR / "logs" / "zenodo_4010759.json"
    if not meta_path.exists():
        curl_download(ZENODO_API_URL, meta_path, resume=False)

    data = json.loads(meta_path.read_text(encoding="utf-8"))
    files = data.get("files", [])

    zip_entries = []
    for f in files:
        key = f.get("key") or f.get("filename")
        links = f.get("links", {})
        url = links.get("self") or links.get("download")
        checksum = f.get("checksum", "")
        expected_md5 = checksum.split("md5:")[-1].strip() if "md5:" in checksum else ""
        if key and key.endswith(".zip") and url:
            zip_entries.append((key, url, expected_md5, int(f.get("size", 0))))

    zip_entries.sort(key=lambda x: x[0])
    total = len(zip_entries)
    print(f"Found {total} zip parts in Zenodo record 4010759 (workers={args.workers}).", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(process_part, idx, total, key, url, expected_md5, size_bytes)
            for idx, (key, url, expected_md5, size_bytes) in enumerate(zip_entries, start=1)
        ]
        for fut in as_completed(futures):
            fut.result()

    verify_dataset_summary()


if __name__ == "__main__":
    main()
