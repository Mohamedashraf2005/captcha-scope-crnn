"""Create visual comparisons for raw, OpenCV preprocessing and augmentation."""
from pathlib import Path
import argparse, sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocessing.preprocessing import read_grayscale, apply_preprocessing, resize_and_pad
from augmentation.augmentation import augment_image

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, help="Folder containing train.csv and images/")
    p.add_argument("--output-dir", default=str(ROOT / "experiments" / "visuals"))
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    data_root, out_dir = Path(args.data_root), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_root / "train.csv")
    rows = df.sample(min(args.count, len(df)), random_state=args.seed)

    methods = ["raw", "gaussian", "clahe", "adaptive_threshold"]
    fig, axes = plt.subplots(len(rows), len(methods) + 1, figsize=(14, 2.2 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    for r, (_, row) in enumerate(rows.iterrows()):
        img = read_grayscale(data_root / row["path"])
        for c, method in enumerate(methods):
            proc = resize_and_pad(apply_preprocessing(img, method))
            axes[r, c].imshow(proc, cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_title(method if r == 0 else "")
            axes[r, c].axis("off")
        aug = augment_image(resize_and_pad(img), rng=np.random.default_rng(args.seed + r))
        axes[r, 4].imshow(aug, cmap="gray", vmin=0, vmax=255)
        axes[r, 4].set_title("augmentation" if r == 0 else "")
        axes[r, 4].axis("off")
        axes[r, 0].set_ylabel(str(row["label"]), rotation=0, labelpad=35)
    fig.tight_layout()
    fig.savefig(out_dir / "preprocessing_augmentation_grid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_dir / 'preprocessing_augmentation_grid.png'}")

if __name__ == "__main__":
    main()
