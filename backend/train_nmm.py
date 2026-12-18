"""Optional learned NMM span classifier (trains on backend/data/nmm/ with signer-independent splits)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from nmm import NmmDetector, extract_span_summary
from recognition import set_deterministic_seed

DATA_NMM_DIR = BACKEND_DIR / "data" / "nmm"
OUT_MODEL_PATH = BACKEND_DIR / "models" / "nmm_classifier.pt"

SPAN_FEATURE_KEYS = [
    "brow_raise_mean",
    "brow_raise_max",
    "brow_raise_frac",
    "brow_furrow_mean",
    "brow_furrow_max",
    "brow_furrow_frac",
    "eye_wide_max",
    "jaw_open_max",
    "frown_mean",
    "yaw_crossings",
    "yaw_amp",
    "pitch_crossings",
    "pitch_amp",
    "mean_abs_roll",
]


def load_nmm_records(data_dir: Path) -> list[tuple[np.ndarray, str, str]]:
    """Return list of (span_summary_vec, condition_label, signer_id)."""
    detector = NmmDetector()
    records: list[tuple[np.ndarray, str, str]] = []
    if not data_dir.exists():
        return records

    for cond_dir in sorted(data_dir.iterdir()):
        if not cond_dir.is_dir():
            continue
        for npy_path in sorted(cond_dir.glob("*.npy")):
            meta_path = npy_path.with_suffix(".json")
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not meta.get("consent_given"):
                continue
            arr = np.load(npy_path).astype(np.float32)
            valid = arr[arr[:, 19] > 0.5]
            if len(valid) < 3:
                continue

            if meta.get("calibration_mean") and meta.get("calibration_std"):
                m = np.asarray(meta["calibration_mean"], dtype=np.float32)
                s = np.asarray(meta["calibration_std"], dtype=np.float32)
            else:
                m, s = detector.pop_mean, detector.pop_std

            z = (valid[:, :19] - m) / np.maximum(s, 1e-3)
            summary = extract_span_summary(z, valid, dt_ms=1000.0 / float(meta.get("fps", 15)))
            vec = np.asarray([summary[k] for k in SPAN_FEATURE_KEYS], dtype=np.float32)
            records.append((vec, cond_dir.name, str(meta["signer_id"])))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Train linear NMM classifier on recorded spans")
    parser.add_argument("--data-dir", type=Path, default=DATA_NMM_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    records = load_nmm_records(args.data_dir)
    signers = sorted({s for _, _, s in records})
    if len(records) < 12 or len(signers) < 2:
        print(
            f"[NMM TRAIN SKIPPED] Need >= 12 consented NMM clips across >= 2 distinct signers "
            f"(found {len(records)} clips, {len(signers)} signers in {args.data_dir}). "
            "Using rule-based detector in backend/nmm.py.",
            flush=True,
        )
        return

    val_signer = signers[-1]
    train_recs = [r for r in records if r[2] != val_signer]
    val_recs = [r for r in records if r[2] == val_signer]

    labels = sorted({r[1] for r in records})
    lbl_to_id = {l: i for i, l in enumerate(labels)}

    x_tr = torch.from_numpy(np.stack([r[0] for r in train_recs]))
    y_tr = torch.tensor([lbl_to_id[r[1]] for r in train_recs], dtype=torch.long)
    x_va = torch.from_numpy(np.stack([r[0] for r in val_recs]))
    y_va = torch.tensor([lbl_to_id[r[1]] for r in val_recs], dtype=torch.long)

    model = nn.Linear(len(SPAN_FEATURE_KEYS), len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-2, weight_decay=1e-2)
    crit = nn.CrossEntropyLoss()

    for _ in range(250):
        opt.zero_grad()
        loss = crit(model(x_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = model(x_va).argmax(dim=-1)
        acc = float((preds == y_va).float().mean().item())

    OUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "labels": labels, "keys": SPAN_FEATURE_KEYS, "val_signer": val_signer, "val_acc": acc}, OUT_MODEL_PATH)
    print(f"Saved learned NMM classifier -> {OUT_MODEL_PATH} | Val signer={val_signer} acc={acc:.2%}")


if __name__ == "__main__":
    main()
