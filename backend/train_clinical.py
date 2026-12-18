"""M5-optimized PyTorch GRU trainer for MED-04 clinical ISL keypoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from recognition import (
    CLINICAL_MODEL_PATH,
    FEATURE_DIM,
    LABEL_MAP_PATH,
    ClinicalGRUModel,
    select_device,
    set_deterministic_seed,
)

DATA_DIR = BACKEND_DIR / "data" / "clinical"


class KeypointDataset(Dataset):
    """Dataset of (30, 152) keypoint clips with optional training-only augmentation."""

    def __init__(
        self,
        samples: list[np.ndarray],
        labels: list[int],
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_clip(self, clip: np.ndarray) -> np.ndarray:
        out = clip.copy()
        seq_len = out.shape[0]

        # 1. Random temporal shift / frame-drop of 1-2 frames
        drop_n = int(self.rng.integers(0, 3))
        if drop_n > 0 and seq_len > drop_n + 2:
            keep_idx = np.sort(self.rng.choice(seq_len, size=seq_len - drop_n, replace=False))
            shifted = out[keep_idx]
            # Resample back to seq_len via nearest/linear index mapping
            resample_idx = np.linspace(0, len(shifted) - 1, seq_len).round().astype(int)
            out = shifted[resample_idx]

        # 2. Slight scale jitter (0.95 - 1.05) on spatial coordinates [0:144]
        scale = float(self.rng.uniform(0.95, 1.05))
        out[:, :144] *= scale

        # 3. Small Gaussian coordinate jitter (std=0.01)
        noise = self.rng.normal(0.0, 0.01, size=out.shape).astype(np.float32)
        out += noise
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        clip = self.samples[idx]
        if self.augment:
            clip = self._augment_clip(clip)
        return torch.from_numpy(clip.astype(np.float32)), torch.tensor(self.labels[idx], dtype=torch.long)


def parse_signers(raw: list[str]) -> set[str]:
    result: set[str] = set()
    for item in raw:
        for part in item.split(","):
            if part.strip():
                result.add(part.strip())
    return result


def load_recorded_samples(
    data_dir: Path,
) -> tuple[list[tuple[np.ndarray, str, str]], list[str]]:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. Record samples at /record first."
        )

    label_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir() and list(d.glob("*.npy"))])
    if not label_names:
        raise RuntimeError(f"No .npy samples found under {data_dir}.")

    records: list[tuple[np.ndarray, str, str]] = []
    for label in label_names:
        for npy_file in sorted((data_dir / label).glob("*.npy")):
            signer = npy_file.stem.rsplit("_", 1)[0]
            arr = np.load(npy_file).astype(np.float32)
            records.append((arr, label, signer))
    return records, label_names


def split_records(
    records: list[tuple[np.ndarray, str, str]],
    label_to_id: dict[str, int],
    train_signers: set[str],
    val_signers: set[str],
    seed: int,
) -> tuple[list[np.ndarray], list[int], list[np.ndarray], list[int]]:
    overlap = train_signers & val_signers
    if overlap:
        raise ValueError(f"Signer-independent split violation! Overlap: {overlap}")

    found_signers = {s for _, _, s in records}
    train_x, train_y, val_x, val_y = [], [], [], []

    if len(found_signers) <= 1 or not (found_signers & val_signers):
        print(
            f"[WARNING] Only signer(s) {sorted(found_signers)} found or no matching val_signers "
            f"{sorted(val_signers)}. Falling back to 80/20 stratified split for quick testing."
        )
        rng = np.random.default_rng(seed)
        by_label: dict[int, list[np.ndarray]] = {}
        for arr, lbl, _ in records:
            by_label.setdefault(label_to_id[lbl], []).append(arr)

        for cid, clips in by_label.items():
            idx = np.arange(len(clips))
            rng.shuffle(idx)
            n_val = max(1, int(round(len(clips) * 0.2))) if len(clips) > 1 else 0
            for i in idx[n_val:]:
                train_x.append(clips[i])
                train_y.append(cid)
            for i in idx[:n_val]:
                val_x.append(clips[i])
                val_y.append(cid)
        if not val_x:
            val_x, val_y = list(train_x), list(train_y)
        return train_x, train_y, val_x, val_y

    for arr, lbl, signer in records:
        cid = label_to_id[lbl]
        if signer in train_signers:
            train_x.append(arr)
            train_y.append(cid)
        elif signer in val_signers:
            val_x.append(arr)
            val_y.append(cid)

    if not train_x or not val_x:
        raise RuntimeError(
            f"Empty split: train={len(train_x)}, val={len(val_x)} for train={train_signers}, val={val_signers}"
        )
    return train_x, train_y, val_x, val_y


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total = 0
    top1 = 0
    top3 = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            k = min(3, logits.shape[-1])
            preds = logits.topk(k=k, dim=-1).indices
            total += y.size(0)
            top1 += int((preds[:, 0] == y).sum().item())
            top3 += int((preds == y.unsqueeze(1)).any(dim=1).sum().item())
    return top1 / max(1, total), top3 / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M5 Clinical GRU ISL Classifier")
    parser.add_argument("--train-signers", nargs="+", default=["signerA"])
    parser.add_argument("--val-signers", nargs="+", default=["signerB"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    device = select_device(prefer_mps=True)

    train_signers = parse_signers(args.train_signers)
    val_signers = parse_signers(args.val_signers)

    records, label_names = load_recorded_samples(args.data_dir)
    label_to_id = {lbl: idx for idx, lbl in enumerate(label_names)}

    train_x, train_y, val_x, val_y = split_records(
        records, label_to_id, train_signers, val_signers, args.seed
    )

    seq_len = int(train_x[0].shape[0])
    feature_dim = int(train_x[0].shape[1])

    train_ds = KeypointDataset(train_x, train_y, augment=True, seed=args.seed)
    val_ds = KeypointDataset(val_x, val_y, augment=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = ClinicalGRUModel(
        input_dim=feature_dim,
        hidden_size=128,
        num_layers=2,
        dropout=0.25,
        num_classes=len(label_names),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_top1 = -1.0
    best_state = None

    print(
        f"Training ClinicalGRUModel on {device} | classes={len(label_names)} "
        f"| train={len(train_ds)} | val={len(val_ds)} | seed={args.seed}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * y.size(0)

        val_top1, val_top3 = evaluate(model, val_loader, device)
        if val_top1 >= best_val_top1:
            best_val_top1 = val_top1
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs} | loss={total_loss / len(train_ds):.4f} "
                f"| val_top1={val_top1:.2%} | val_top3={val_top3:.2%}"
            )

    assert best_state is not None
    CLINICAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "feature_dim": feature_dim,
            "seq_len": seq_len,
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.25,
            "num_classes": len(label_names),
        },
        CLINICAL_MODEL_PATH,
    )
    LABEL_MAP_PATH.write_text(
        json.dumps({"id_to_label": label_names, "label_to_id": label_to_id}, indent=2),
        encoding="utf-8",
    )

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    final_top1, final_top3 = evaluate(model, val_loader, device)
    print(f"Saved best checkpoint -> {CLINICAL_MODEL_PATH}")
    print(f"Saved label map -> {LABEL_MAP_PATH}")
    print(f"Held-out Top-1 Accuracy: {final_top1:.2%} | Top-3 Accuracy: {final_top3:.2%}")


if __name__ == "__main__":
    main()
