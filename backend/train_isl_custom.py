"""ISL trainer for MED-04 (merges your recordings with INCLUDE clinical features).

Trains a lightweight ClinicalGRUModel on 144-dim hand+pose clips so the live
streaming recognizer can classify the signs you actually recorded, while keeping
the bundled INCLUDE clinical vocabulary (DOCTOR, MEDICINE, THANKYOU, SICK, ...)
working.

Your recordings are read from backend/data/clinical/<LABEL>/*.npy or
backend/data/isl/<LABEL>/*.npy. Clips saved by the old Single Sign Mode are
(T, 152) with the last 8 dims being face blendshapes; they are sliced to the
first FEATURE_DIM_NO_FACE (144) dims, which is exactly the hand(126)+pose(18)
vector the live model consumes. Clips saved by Basic ISL Mode are already (T, 144).

INCLUDE 144-dim features (backend/data/include/features_144 via manifest_144.csv)
are merged in for the clinical label set, plus NO_SIGN rest frames for rejection.

Usage:
    ./backend/.venv/bin/python backend/train_isl_custom.py \
        --data-dir backend/data/clinical --epochs 120
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import FEATURE_DIM_NO_FACE, FEATURE_DIM_WITH_FACE
from recognition import (
    CUSTOM_ISL_LABEL_MAP_PATH,
    CUSTOM_ISL_MODEL_PATH,
    ClinicalGRUModel,
    select_device,
    set_deterministic_seed,
)

DATA_ISL_DIR = BACKEND_DIR / "data" / "isl"
DATA_CLINICAL_DIR = BACKEND_DIR / "data" / "clinical"
INCLUDE_DIR = BACKEND_DIR / "data" / "include"
CLINICAL_LABEL_MAP = BACKEND_DIR / "models" / "label_map_clinical_144.json"


def resample_clip(arr: np.ndarray, seq_len: int) -> np.ndarray:
    """Linearly resample a (T, D) clip to (seq_len, D) along the time axis."""
    t = arr.shape[0]
    if t == seq_len:
        return arr.astype(np.float32)
    idx = np.linspace(0.0, t - 1, seq_len)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (idx - lo)[:, None].astype(np.float32)
    return (arr[lo] * (1.0 - w) + arr[hi] * w).astype(np.float32)


def to_144(arr: np.ndarray) -> np.ndarray | None:
    """Coerce a clip to 144 dims. 152-dim clips drop the trailing 8 face dims."""
    if arr.ndim != 2:
        return None
    if arr.shape[1] == FEATURE_DIM_NO_FACE:
        return arr.astype(np.float32)
    if arr.shape[1] == FEATURE_DIM_WITH_FACE:
        return arr[:, :FEATURE_DIM_NO_FACE].astype(np.float32)
    return None


def load_clinical_labels() -> list[str]:
    if not CLINICAL_LABEL_MAP.exists():
        return []
    data = json.loads(CLINICAL_LABEL_MAP.read_text(encoding="utf-8"))
    return [lbl for lbl in data["id_to_label"] if lbl != "NO_SIGN"]


def load_user_records(data_dir: Path, seq_len: int):
    """Load user recordings. Returns (records, labels, stats, skipped)."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data dir not found: {data_dir}. Record clips at /record first."
        )
    records: list[tuple[np.ndarray, str, str]] = []
    stats: Counter = Counter()
    skipped: Counter = Counter()
    labels: list[str] = []
    for label_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        files = sorted(label_dir.glob("*.npy"))
        if not files:
            continue
        labels.append(label_dir.name)
        for npy_file in files:
            arr = to_144(np.load(npy_file))
            if arr is None:
                skipped[label_dir.name] += 1
                continue
            if not np.all(np.isfinite(arr)):
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            signer = npy_file.stem.rsplit("_", 1)[0]
            records.append((resample_clip(arr, seq_len), label_dir.name, signer))
            stats[label_dir.name] += 1
    if not records:
        raise RuntimeError(f"No usable 144/152-dim clips found under {data_dir}.")
    return records, labels, dict(stats), dict(skipped)


def load_include_records(include_dir: Path, allowed: set[str], seq_len: int):
    """Load INCLUDE 144-dim train/val clips for the allowed labels."""
    manifest = include_dir / f"manifest_{FEATURE_DIM_NO_FACE}.csv"
    if not manifest.exists():
        return [], [], {}
    train: list[tuple[np.ndarray, str]] = []
    val: list[tuple[np.ndarray, str]] = []
    stats: Counter = Counter()
    for row in csv.DictReader(manifest.open("r", encoding="utf-8")):
        lbl = row["label"].strip().upper()
        if lbl not in allowed:
            continue
        path = ROOT_DIR / row["npy_path"]
        if not path.exists():
            continue
        arr = resample_clip(np.load(path).astype(np.float32), seq_len)
        (val if row["split"].strip().lower() == "val" else train).append((arr, lbl))
        stats[lbl] += 1
    return train, val, dict(stats)


def load_include_nosign(include_dir: Path, seq_len: int):
    """Load NO_SIGN rest/transition frames from INCLUDE for rejection training."""
    trans = sorted((include_dir / f"transitions_train_{FEATURE_DIM_NO_FACE}").glob("*.npy"))
    if not trans:
        return [], []
    n_val = max(1, len(trans) // 8)
    val = [(resample_clip(np.load(p).astype(np.float32), seq_len), "NO_SIGN") for p in trans[:n_val]]
    train = [(resample_clip(np.load(p).astype(np.float32), seq_len), "NO_SIGN") for p in trans[n_val:]]
    return train, val


class IslClipDataset(Dataset):
    """Dataset of (seq_len, 144) clips with light training-only augmentation."""

    def __init__(self, samples, labels, augment=False, seed=42):
        self.samples = samples
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, clip: np.ndarray) -> np.ndarray:
        out = clip.copy()
        drop_n = int(self.rng.integers(0, 3))
        if drop_n > 0 and out.shape[0] > drop_n + 2:
            keep = np.sort(self.rng.choice(out.shape[0], size=out.shape[0] - drop_n, replace=False))
            out = resample_clip(out[keep], clip.shape[0])
        out *= float(self.rng.uniform(0.95, 1.05))
        out += self.rng.normal(0.0, 0.01, size=out.shape).astype(np.float32)
        return out

    def __getitem__(self, idx: int):
        clip = self.samples[idx]
        if self.augment:
            clip = self._augment(clip)
        return torch.from_numpy(clip.astype(np.float32)), torch.tensor(self.labels[idx], dtype=torch.long)


def split_user_records(records, mode: str, train_signers: set[str], val_signers: set[str], seed: int):
    """Return (train_records, val_records). mode: 'stratified' or 'signer'."""
    if mode == "signer":
        overlap = train_signers & val_signers
        if overlap:
            raise ValueError(f"Signer split overlap: {overlap}")
        train = [r for r in records if r[2] in train_signers]
        val = [r for r in records if r[2] in val_signers]
        if not train:
            raise RuntimeError(f"No train clips for signers {sorted(train_signers)}")
        return train, val

    # Stratified per-label 80/20 (NOT signer-disjoint -> accuracy is provisional).
    rng = np.random.default_rng(seed)
    by_label: dict[str, list] = {}
    for r in records:
        by_label.setdefault(r[1], []).append(r)
    train, val = [], []
    for label, items in by_label.items():
        idx = np.arange(len(items))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(items) * 0.2))) if len(items) > 1 else 0
        for i in idx[n_val:]:
            train.append(items[i])
        for i in idx[:n_val]:
            val.append(items[i])
    return train, val


def build_dataset(args):
    user_records, user_labels, user_stats, skipped = load_user_records(args.data_dir, args.seq_len)
    print(f"User recordings: {user_stats} (total {sum(user_stats.values())})")
    if skipped:
        print(f"[WARNING] Skipped clips with unsupported dims: {skipped}")

    clinical_labels = load_clinical_labels()
    allowed = set(user_labels) | set(clinical_labels)

    inc_train, inc_val, inc_stats = [], [], {}
    ns_train, ns_val = [], []
    if not args.no_include:
        inc_train, inc_val, inc_stats = load_include_records(args.include_dir, allowed, args.seq_len)
        ns_train, ns_val = load_include_nosign(args.include_dir, args.seq_len)
        print(f"Merged INCLUDE 144 clip counts: {inc_stats}")
        print(f"NO_SIGN rest clips: train={len(ns_train)} val={len(ns_val)}")

    user_train, user_val = split_user_records(
        user_records, args.split_mode, parse_signers(args.train_signers), parse_signers(args.val_signers), args.seed
    )
    if args.split_mode == "signer":
        print(f"Signer-disjoint split: train={len(user_train)} val={len(user_val)}")
    else:
        print(
            f"[WARNING] '{args.split_mode}' split is NOT signer-disjoint; "
            f"reported accuracy is provisional. train={len(user_train)} val={len(user_val)}"
        )

    label_names = ["NO_SIGN"] + sorted(allowed - {"NO_SIGN"})
    label_to_id = {lbl: i for i, lbl in enumerate(label_names)}

    train_samples = [r[0] for r in user_train] + [a for a, _ in inc_train] + [a for a, _ in ns_train]
    train_labels = [label_to_id[r[1]] for r in user_train] + [label_to_id[l] for _, l in inc_train] + [
        label_to_id["NO_SIGN"]
    ] * len(ns_train)
    val_samples = [r[0] for r in user_val] + [a for a, _ in inc_val] + [a for a, _ in ns_val]
    val_labels = [label_to_id[r[1]] for r in user_val] + [label_to_id[l] for _, l in inc_val] + [
        label_to_id["NO_SIGN"]
    ] * len(ns_val)

    user_only = sorted(set(user_labels) - set(clinical_labels))
    print(f"Classes ({len(label_names)}): {label_names}")
    print(f"User-only classes (INCLUDE has none): {user_only}")
    train_counts = Counter(train_labels)
    rare = [label_names[i] for i in range(len(label_names)) if 0 < train_counts.get(i, 0) < 3]
    if rare:
        print(f"[WARNING] Classes with <3 training clips (overfit risk): {rare}")
    print(f"Train total={len(train_samples)} | Val total={len(val_samples)}")
    return train_samples, train_labels, val_samples, val_labels, label_names, label_to_id


def parse_signers(raw: list[str]) -> set[str]:
    return {p.strip() for item in raw for p in item.split(",") if p.strip()}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    total = top1 = top3 = 0
    conf_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)
            k = min(3, logits.shape[-1])
            preds = logits.topk(k=k, dim=-1).indices
            total += y.size(0)
            top1 += int((preds[:, 0] == y).sum().item())
            top3 += int((preds == y.unsqueeze(1)).any(dim=1).sum().item())
            conf_sum += float(probs.max(dim=-1).values.sum().item())
    return top1 / max(1, total), top3 / max(1, total), conf_sum / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a merged custom ISL GRU (144-dim).")
    parser.add_argument("--data-dir", type=Path, default=DATA_CLINICAL_DIR)
    parser.add_argument("--include-dir", type=Path, default=INCLUDE_DIR)
    parser.add_argument("--no-include", action="store_true", help="Train on your clips only.")
    parser.add_argument("--split-mode", choices=["stratified", "signer"], default="stratified")
    parser.add_argument("--train-signers", nargs="+", default=["signerA"])
    parser.add_argument("--val-signers", nargs="+", default=["signerB"])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-model", type=Path, default=CUSTOM_ISL_MODEL_PATH)
    parser.add_argument("--out-label-map", type=Path, default=CUSTOM_ISL_LABEL_MAP_PATH)
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    device = select_device(prefer_mps=True)

    train_x, train_y, val_x, val_y, label_names, label_to_id = build_dataset(args)

    train_ds = IslClipDataset(train_x, train_y, augment=True, seed=args.seed)
    val_ds = IslClipDataset(val_x, val_y, augment=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = ClinicalGRUModel(
        input_dim=FEATURE_DIM_NO_FACE,
        hidden_size=128,
        num_layers=2,
        dropout=0.25,
        num_classes=len(label_names),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    counts = np.bincount(np.asarray(train_y), minlength=len(label_names)).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / (len(label_names) * np.maximum(counts, 1.0)), 1.0)
    weights = np.clip(weights, 0.2, 8.0)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))

    print(
        f"Training on {device} | classes={len(label_names)} | seq_len={args.seq_len} "
        f"| train={len(train_ds)} | val={len(val_ds)} | epochs={args.epochs}"
    )

    best_top1 = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * y.size(0)

        val_top1, val_top3, _ = evaluate(model, val_loader, device)
        if val_top1 >= best_top1:
            best_top1 = val_top1
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs} | loss={total_loss / max(1, len(train_ds)):.4f} "
                f"| val_top1={val_top1:.2%} | val_top3={val_top3:.2%}"
            )

    assert best_state is not None
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "feature_dim": FEATURE_DIM_NO_FACE,
            "seq_len": args.seq_len,
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.25,
            "num_classes": len(label_names),
            "rejection_threshold": 0.45,
        },
        args.out_model,
    )
    args.out_label_map.parent.mkdir(parents=True, exist_ok=True)
    args.out_label_map.write_text(
        json.dumps(
            {
                "id_to_label": label_names,
                "label_to_id": label_to_id,
                "feature_dim": FEATURE_DIM_NO_FACE,
                "seq_len": args.seq_len,
                "rejection_threshold": 0.45,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    final_top1, final_top3, mean_conf = evaluate(model, val_loader, device)
    print(f"Saved checkpoint -> {args.out_model}")
    print(f"Saved label map  -> {args.out_label_map}")
    print(
        f"Held-out Top-1={final_top1:.2%} | Top-3={final_top3:.2%} | mean top-1 conf={mean_conf:.3f}"
        + ("" if args.split_mode == "signer" else " (PROVISIONAL: not signer-disjoint)")
    )


if __name__ == "__main__":
    main()
