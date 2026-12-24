"""CAPTCHA-Scope: shared data pipeline for the synthetic OCR dataset.

Put this module in the repository root beside preprocessing/ and augmentation/.
Run: python data_pipeline.py --data-root /path/to/captcha_subset
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from preprocessing.preprocessing import (
    SUPPORTED_METHODS, read_grayscale, apply_preprocessing,
    resize_and_pad, normalize_image,
)
from augmentation.augmentation import augment_image


H, W = 32, 256
CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0
CHAR2IDX = {char: i + 1 for i, char in enumerate(CHARS)}
IDX2CHAR = {i: char for char, i in CHAR2IDX.items()}
NUM_CLASSES = len(CHARS) + 1

# Aliases matching Member 1's notebook.
char2idx, idx2char = CHAR2IDX, IDX2CHAR
SPLITS = ("train", "val", "test")


def read_split(root, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split!r}")

    # Preserve case, leading zeros and strings that pandas might treat as NA.
    frame = pd.read_csv(
        Path(root) / f"{split}.csv",
        dtype={"path": str, "label": str},
        keep_default_na=False,
    )
    if not {"path", "label"}.issubset(frame.columns) or frame.empty:
        raise ValueError(f"{split}.csv must contain non-empty path and label columns")

    valid = frame["label"].map(
        lambda label: 4 <= len(label) <= 8 and all(c in CHAR2IDX for c in label)
    )
    if not valid.all():
        raise ValueError(f"{split}: {(~valid).sum()} invalid labels")
    if frame["label"].duplicated().any():
        raise ValueError(f"{split}: duplicate labels")
    if (frame["path"].str.strip() == "").any():
        raise ValueError(f"{split}: empty paths")
    if frame["path"].duplicated().any():
        raise ValueError(f"{split}: duplicate image paths")
    return frame.reset_index(drop=True)


def validate_dataset(root, check_files=False):
    root = Path(root)
    with (root / "meta.json").open(encoding="utf-8") as f:
        meta = json.load(f)

    expected = {"chars": CHARS, "blank": BLANK, "H": H, "W": W}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"meta.json: unexpected {key}: {meta.get(key)!r}")

    frames = {split: read_split(root, split) for split in SPLITS}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            for col in ("label", "path"):
                overlap = set(frames[a][col]) & set(frames[b][col])
                if overlap:
                    raise ValueError(f"{a}/{b}: {len(overlap)} overlapping {col}s")

    counts = {s: len(df) for s, df in frames.items()}
    if "total" in meta and meta["total"] != sum(counts.values()):
        raise ValueError(f"Split counts disagree with meta.json: {counts}")

    if check_files:
        for split, frame in frames.items():
            missing = [p for p in frame["path"] if not (root / p).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{split}: {len(missing)} missing images; first: {missing[0]}"
                )

    return counts


def augment_with_margin(image, rng):
    """Add a small guard band before affine transforms to reduce clipping."""
    h, w = image.shape
    # Member 2 uses +/-3 degrees and translations up to 2.5% of each axis.
    mx = int(np.ceil(0.04 * w + 0.04 * h)) + 2
    my = int(np.ceil(0.04 * h + 0.04 * w)) + 2
    # Respect the approximate existing background rather than always adding white.
    edges = np.concatenate((image[0], image[-1], image[:, 0], image[:, -1]))
    background = int(np.median(edges))
    padded = np.pad(image, ((my, my), (mx, mx)), mode="constant",
                    constant_values=background)
    return augment_image(padded, rng=rng, pad_value=background)


class CaptchaDataset(Dataset):
    """Returns (image [1,H,W] in [-1,1], encoded target, original label)."""

    def __init__(self, root, split="train", preprocessing="raw",
                 augment=False, seed=42):
        if preprocessing not in SUPPORTED_METHODS:
            raise ValueError(f"Choose preprocessing from {SUPPORTED_METHODS}")
        if augment and split != "train":
            raise ValueError("Augmentation is only permitted on the training split")

        self.root = Path(root)
        self.split = split
        self.frame = read_split(self.root, split)
        self.preprocessing = preprocessing
        self.augment = augment
        self.seed = seed
        self._rng = None
        self._rng_seed = None

    def __len__(self):
        return len(self.frame)

    def _augmentation_rng(self):
        worker = get_worker_info()
        seed = worker.seed if worker else self.seed
        if self._rng is None or seed != self._rng_seed:
            self._rng = np.random.default_rng(seed)
            self._rng_seed = seed
        return self._rng

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image = read_grayscale(self.root / row["path"])

        if self.augment:
            image = augment_with_margin(image, self._augmentation_rng())

        # Raw means no enhancement, not no resize or normalization.
        image = apply_preprocessing(image, method=self.preprocessing)
        image = resize_and_pad(image, target_height=H, target_width=W)
        image = normalize_image(image, output_range=(-1.0, 1.0))

        x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).unsqueeze(0)
        label = row["label"]
        y = torch.tensor([CHAR2IDX[c] for c in label], dtype=torch.long)
        return x, y, label


def collate_ctc(batch):
    images, targets, labels = zip(*batch)
    return (
        torch.stack(images),
        torch.cat(targets),
        torch.tensor([len(t) for t in targets], dtype=torch.long),
        list(labels),
    )


def get_loaders(root, batch_size=64, num_workers=0,
                preprocessing="raw", augment=False, seed=42):
    """Use the same enhancement in every split; random augmentation only in train."""
    validate_dataset(root)

    loaders = []
    for i, split in enumerate(SPLITS):
        ds = CaptchaDataset(root, split, preprocessing,
                            augment=(augment and split == "train"), seed=seed)
        generator = torch.Generator().manual_seed(seed + i)
        loaders.append(DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, collate_fn=collate_ctc,
            pin_memory=torch.cuda.is_available(), generator=generator,
        ))
    return tuple(loaders)


def min_ctc_timesteps(targets, lengths):
    """Per-label minimum CTC time steps, including blanks for adjacent repeats."""
    chunks = targets.split(lengths.tolist())
    return torch.tensor(
        [len(t) + int((t[1:] == t[:-1]).sum()) for t in chunks],
        dtype=torch.long,
    )


def check_batch(batch):
    images, targets, lengths, labels = batch
    if images.ndim != 4 or images.shape[1:] != (1, H, W):
        raise AssertionError(f"Unexpected images shape: {tuple(images.shape)}")
    if images.dtype != torch.float32 or not torch.isfinite(images).all():
        raise AssertionError("Expected finite float32 images")
    if float(images.min()) < -1.00001 or float(images.max()) > 1.00001:
        raise AssertionError("Images must be in [-1, 1]")
    if targets.dtype != torch.long or lengths.dtype != torch.long:
        raise AssertionError("CTC targets and lengths must be int64")
    if lengths.sum().item() != targets.numel() or len(labels) != len(images):
        raise AssertionError("Invalid flattened CTC targets")
    if len(lengths) != len(images):
        raise AssertionError("Missing target lengths")
    if not ((targets > BLANK) & (targets < NUM_CLASSES)).all():
        raise AssertionError("Invalid CTC target indices")

    decoded = [
        "".join(IDX2CHAR[i] for i in seq.tolist())
        for seq in targets.split(lengths.tolist())
    ]
    if decoded != labels:
        raise AssertionError("Label encoding round-trip failed")


def smoke_test(root, batch_size=16, num_workers=0, check_files=False):
    counts = validate_dataset(root, check_files=check_files)
    print("Split validation:", counts)

    for method in SUPPORTED_METHODS:
        train, val, test = get_loaders(
            root, batch_size=batch_size, num_workers=num_workers,
            preprocessing=method, augment=False,
        )
        for name, loader in zip(SPLITS, (train, val, test)):
            batch = next(iter(loader))
            check_batch(batch)
            print(f"PASS {method:18s} {name:5s} {tuple(batch[0].shape)}")

    train, val, test = get_loaders(
        root, batch_size=batch_size, num_workers=num_workers, augment=True,
    )
    batch = next(iter(train))
    check_batch(batch)
    for ds in (val.dataset, test.dataset):
        assert not ds.augment
        assert torch.equal(ds[0][0], ds[0][0]), "Evaluation must be deterministic"

    print("PASS train-only augmentation and deterministic evaluation")
    print("Sample minimum CTC time steps:", min_ctc_timesteps(batch[1], batch[2]).tolist())
    print("Data pipeline smoke test passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--check-files", action="store_true")
    args = parser.parse_args()
    smoke_test(args.data_root, args.batch_size, args.num_workers, args.check_files)
