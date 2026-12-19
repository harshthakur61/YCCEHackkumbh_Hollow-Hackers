"""Autonomous M5-optimized PyTorch GRU trainer on AI4Bharat INCLUDE + NO_SIGN.

Strictly uses official INCLUDE train/val splits (never touches test split).
Supports --no-face (144-dim ablation) and --hparam-search (dev-only selection).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import FEATURE_DIM_NO_FACE, FEATURE_DIM_WITH_FACE, WINDOW
from recognition import (
    CLINICAL_MODEL_PATH,
    LABEL_MAP_PATH,
    ClinicalGRUModel,
    select_device,
    set_deterministic_seed,
)

INCLUDE_DIR = ROOT_DIR / "backend" / "data" / "include"
METADATA_PATH = BACKEND_DIR / "models" / "model_metadata.json"
LAST_CKPT_PATH = BACKEND_DIR / "models" / "last_epoch.pt"


def resample_sequence(arr: np.ndarray, target_len: int) -> np.ndarray:
    if len(arr) == target_len:
        return arr
    if len(arr) == 0:
        return np.zeros((target_len, arr.shape[1]), dtype=np.float32)
    idx = np.linspace(0, len(arr) - 1, target_len).round().astype(int)
    return arr[idx]


class IncludeKeypointDataset(Dataset):
    """Dataset of INCLUDE + NO_SIGN keypoint clips with heavy training-only augmentation."""

    def __init__(
        self,
        paths: list[Path],
        labels: list[int],
        window_size: int = WINDOW,
        include_face: bool = True,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.paths = paths
        self.labels = labels
        self.window_size = window_size
        self.include_face = include_face
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def _augment(self, clip: np.ndarray) -> np.ndarray:
        out = clip.copy()
        n = len(out)

        # 1. Speed warp (0.8-1.2x) + random temporal crop (16-30 frames) -> WINDOW
        warp = float(self.rng.uniform(0.8, 1.2))
        crop_len = int(self.rng.integers(16, 31))
        eff_len = max(4, min(n, int(round(crop_len * warp))))
        if n > eff_len:
            start = int(self.rng.integers(0, n - eff_len + 1))
            out = out[start : start + eff_len]

        # 2. Random temporal frame drop (1-2 frames) & resample to WINDOW
        drop_n = int(self.rng.integers(0, 3))
        if drop_n > 0 and len(out) > drop_n + 2:
            keep = np.sort(self.rng.choice(len(out), size=len(out) - drop_n, replace=False))
            out = out[keep]
        out = resample_sequence(out, self.window_size)

        # 3. Scale jitter (0.95-1.05) on spatial coords [0:144]
        scale = float(self.rng.uniform(0.95, 1.05))
        out[:, :144] *= scale

        # 4. Small 2D rotation jitter (+-5 deg) on x,y of hands + pose
        angle = float(self.rng.uniform(-5.0, 5.0)) * (math.pi / 180.0)
        ca, sa = math.cos(angle), math.sin(angle)
        xs = out[:, 0:144:3].copy()
        ys = out[:, 1:144:3].copy()
        out[:, 0:144:3] = ca * xs - sa * ys
        out[:, 1:144:3] = sa * xs + ca * ys

        # 5. Random hand-landmark dropout (p=0.10) simulating tracking loss
        if self.rng.random() < 0.10:
            drop_mask = self.rng.random(len(out)) < 0.25
            if self.rng.random() < 0.5:
                out[drop_mask, 0:63] = 0.0
            else:
                out[drop_mask, 63:126] = 0.0

        # 6. Left-right mirror with proper handedness & pose-pair swapping (p=0.5)
        if self.rng.random() < 0.50:
            out[:, 0:144:3] *= -1.0
            # Swap hand 0 [0:63] <-> hand 1 [63:126]
            h0 = out[:, 0:63].copy()
            out[:, 0:63] = out[:, 63:126]
            out[:, 63:126] = h0
            # Swap pose L/R pairs: shoulders [126:129]<->[129:132], elbows [132:135]<->[135:138], wrists [138:141]<->[141:144]
            for base in (126, 132, 138):
                tmp = out[:, base : base + 3].copy()
                out[:, base : base + 3] = out[:, base + 3 : base + 6]
                out[:, base + 3 : base + 6] = tmp
            if self.include_face and out.shape[1] >= 152:
                out[:, 151] *= -1.0  # headYaw

        # 7. Gaussian coordinate jitter (std=0.01)
        out += self.rng.normal(0.0, 0.01, size=out.shape).astype(np.float32)
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        arr = np.load(self.paths[idx]).astype(np.float32)
        if self.augment:
            arr = self._augment(arr)
        else:
            arr = resample_sequence(arr, self.window_size)
        return torch.from_numpy(arr), torch.tensor(self.labels[idx], dtype=torch.long)


def load_clinical_gloss_set() -> set[str]:
    vocab_path = ROOT_DIR / "assets" / "clinical_vocabulary.json"
    data = json.loads(vocab_path.read_text(encoding="utf-8"))
    return {str(g).strip().upper() for p in data["clinical_phrases"] for g in p["glosses"]}


def load_include_splits(
    dim: int,
    clinical_only: bool = False,
) -> tuple[list[Path], list[int], list[Path], list[int], list[str], dict[str, int]]:
    manifest = INCLUDE_DIR / f"manifest_{dim}.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}. Run backend/prepare_include.py first.")

    allowed_clinical = load_clinical_gloss_set() if clinical_only else None
    train_rows: list[tuple[Path, str]] = []
    val_rows: list[tuple[Path, str]] = []
    labels_set: set[str] = {"NO_SIGN"}

    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"].strip().lower()
            lbl = row["label"].strip().upper()
            if allowed_clinical is not None and lbl not in allowed_clinical:
                continue
            p = ROOT_DIR / row["npy_path"]
            if not p.exists():
                continue
            if sp == "train":
                train_rows.append((p, lbl))
                labels_set.add(lbl)
            elif sp == "val":
                val_rows.append((p, lbl))
                labels_set.add(lbl)

    # Add NO_SIGN from train-split transition/rest corpus only
    trans_train = sorted((INCLUDE_DIR / f"transitions_train_{dim}").glob("*.npy"))
    n_val_nosign = max(1, len(trans_train) // 8)
    for p in trans_train[n_val_nosign:]:
        train_rows.append((p, "NO_SIGN"))
    for p in trans_train[:n_val_nosign]:
        val_rows.append((p, "NO_SIGN"))

    id_to_label = ["NO_SIGN"] + sorted(labels_set - {"NO_SIGN"})
    label_to_id = {lbl: i for i, lbl in enumerate(id_to_label)}

    train_paths = [p for p, _ in train_rows]
    train_y = [label_to_id[lbl] for _, lbl in train_rows]
    val_paths = [p for p, _ in val_rows]
    val_y = [label_to_id[lbl] for _, lbl in val_rows]

    split_sizes = {"train": len(train_paths), "val": len(val_paths)}
    return train_paths, train_y, val_paths, val_y, id_to_label, split_sizes


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total = 0
    top1 = 0
    top3 = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            k = min(3, logits.shape[-1])
            preds = logits.topk(k=k, dim=-1).indices
            total += y.size(0)
            top1 += int((preds[:, 0] == y).sum().item())
            top3 += int((preds == y.unsqueeze(1)).any(dim=1).sum().item())
    return top1 / max(1, total), top3 / max(1, total)


def train_single_run(
    train_paths: list[Path],
    train_y: list[int],
    val_paths: list[Path],
    val_y: list[int],
    id_to_label: list[str],
    dim: int,
    include_face: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    patience: int,
    seed: int,
) -> tuple[float, float, dict[str, torch.Tensor]]:
    set_deterministic_seed(seed)
    device = select_device(prefer_mps=True)

    train_ds = IncludeKeypointDataset(train_paths, train_y, WINDOW, include_face, augment=True, seed=seed)
    val_ds = IncludeKeypointDataset(val_paths, val_y, WINDOW, include_face, augment=False, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    counts = np.bincount(np.asarray(train_y), minlength=len(id_to_label)).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / (len(id_to_label) * np.maximum(counts, 1.0)), 1.0)
    weights = np.clip(weights, 0.2, 5.0)
    class_weights = torch.from_numpy(weights).to(device)

    model = ClinicalGRUModel(
        input_dim=dim,
        hidden_size=128,
        num_layers=2,
        dropout=dropout,
        num_classes=len(id_to_label),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.08)

    best_top1 = -1.0
    best_top3 = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * y.size(0)
        scheduler.step()

        val_top1, val_top3 = evaluate_loader(model, val_loader, device)
        torch.save(
            {"epoch": epoch, "model_state_dict": model.state_dict(), "val_top1": val_top1},
            LAST_CKPT_PATH,
        )

        if val_top1 > best_top1:
            best_top1 = val_top1
            best_top3 = val_top3
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:03d}/{epochs} | loss={total_loss/len(train_ds):.4f} "
                f"| dev_top1={val_top1:.2%} | dev_top3={val_top3:.2%}",
                flush=True,
            )
        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (best dev_top1={best_top1:.2%})", flush=True)
            break

    assert best_state is not None
    return best_top1, best_top3, best_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ClinicalGRUModel on AI4Bharat INCLUDE")
    parser.add_argument("--no-face", action="store_true")
    parser.add_argument("--clinical-only", action="store_true", help="Train only on clinical_vocabulary.json glosses + NO_SIGN")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hparam-search", action="store_true")
    parser.add_argument("--model-out", type=Path, default=None)
    parser.add_argument("--label-map-out", type=Path, default=None)
    args = parser.parse_args()

    include_face = not args.no_face
    dim = FEATURE_DIM_WITH_FACE if include_face else FEATURE_DIM_NO_FACE
    train_paths, train_y, val_paths, val_y, id_to_label, split_sizes = load_include_splits(
        dim, clinical_only=args.clinical_only
    )

    print(
        f"[train_include] dim={dim} | classes={len(id_to_label)} | train={split_sizes['train']} | dev={split_sizes['val']} | seed={args.seed}",
        flush=True,
    )

    if args.hparam_search:
        configs = [
            {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.25},
            {"lr": 1.5e-3, "weight_decay": 1e-4, "dropout": 0.25},
            {"lr": 2e-3, "weight_decay": 5e-4, "dropout": 0.30},
        ]
    else:
        configs = [{"lr": args.lr, "weight_decay": args.weight_decay, "dropout": args.dropout}]

    best_overall_top1 = -1.0
    best_overall_top3 = 0.0
    best_overall_state = None
    best_cfg = configs[0]

    for idx, cfg in enumerate(configs, start=1):
        print(f"\n[Run {idx}/{len(configs)}] cfg={cfg}", flush=True)
        t1, t3, st = train_single_run(
            train_paths,
            train_y,
            val_paths,
            val_y,
            id_to_label,
            dim,
            include_face,
            args.epochs,
            args.batch_size,
            cfg["lr"],
            cfg["weight_decay"],
            cfg["dropout"],
            args.patience,
            args.seed,
        )
        if t1 > best_overall_top1:
            best_overall_top1 = t1
            best_overall_top3 = t3
            best_overall_state = st
            best_cfg = cfg

    assert best_overall_state is not None
    if args.clinical_only:
        model_out = args.model_out or (BACKEND_DIR / "models" / f"clinical_gru_only_{dim}.pt")
        label_map_out = args.label_map_out or (BACKEND_DIR / "models" / f"label_map_clinical_{dim}.json")
    else:
        model_out = args.model_out or (
            CLINICAL_MODEL_PATH if include_face else BACKEND_DIR / "models" / "clinical_gru_144.pt"
        )
        label_map_out = args.label_map_out or (
            LABEL_MAP_PATH if include_face else BACKEND_DIR / "models" / "label_map_144.json"
        )
    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_overall_state,
            "feature_dim": dim,
            "include_face": include_face,
            "seq_len": WINDOW,
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": best_cfg["dropout"],
            "num_classes": len(id_to_label),
        },
        model_out,
    )

    label_to_id = {lbl: i for i, lbl in enumerate(id_to_label)}
    label_map_out.write_text(
        json.dumps({"id_to_label": id_to_label, "label_to_id": label_to_id}, indent=2),
        encoding="utf-8",
    )

    manifest_path = INCLUDE_DIR / f"manifest_{dim}.csv"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    METADATA_PATH.write_text(
        json.dumps(
            {
                "feature_dim": dim,
                "include_face": include_face,
                "window_length": WINDOW,
                "seed": args.seed,
                "dataset": "AI4Bharat INCLUDE (Zenodo 4010759, CC BY-NC-SA 4.0) + train NO_SIGN transitions",
                "manifest_sha256": manifest_sha,
                "split_sizes": split_sizes,
                "num_classes": len(id_to_label),
                "best_hparams": best_cfg,
                "dev_top1": round(best_overall_top1, 4),
                "dev_top3": round(best_overall_top3, 4),
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\n[train_include] Saved {CLINICAL_MODEL_PATH} | Dev Top-1: {best_overall_top1:.2%} | Dev Top-3: {best_overall_top3:.2%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
