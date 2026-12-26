"""Degrade clean images, then compare adaptive vs fixed with PSNR/SSIM.

Usage:  python evaluate.py CLEAN_FOLDER [--out evaluation]
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from enhance import enhance

rng = np.random.default_rng(42)


def gaussian_noise(x):
    return np.clip(x + rng.normal(0, 20, x.shape), 0, 255).astype(np.uint8)


def salt_pepper(x):
    y, r = x.copy(), rng.random(x.shape[:2])
    y[r < 0.03] = 0
    y[r > 0.97] = 255
    return y


def blur(x):
    return cv2.GaussianBlur(x, (0, 0), 1.8)


def haze(x, t=0.55):
    return np.clip(x * t + 230 * (1 - t), 0, 255).astype(np.uint8)


def uneven(x):
    ramp = np.linspace(0.2, 1.1, x.shape[1])[None, :, None]
    return np.clip(x * ramp, 0, 255).astype(np.uint8)


def low_light(x):
    return (255 * (x / 255.0) ** 2.2).astype(np.uint8)


CASES = {
    "gaussian_noise": gaussian_noise, "salt_pepper": salt_pepper, "blur": blur,
    "haze": haze, "uneven_light": uneven, "low_light": low_light,
    "haze_noise": lambda x: gaussian_noise(haze(x)),
    "lowlight_noise": lambda x: gaussian_noise(low_light(x)),
}


def scores(ref, img):
    return (peak_signal_noise_ratio(ref, img, data_range=255),
            structural_similarity(ref, img, channel_axis=2, data_range=255))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean_folder")
    ap.add_argument("--out", default="evaluation")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "degraded").mkdir(parents=True, exist_ok=True)
    rows = []
    files = sorted(f for f in Path(args.clean_folder).iterdir()
                   if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
    for path in files:
        clean = cv2.imread(str(path))
        for case, degrade in CASES.items():
            bad = degrade(clean)
            cv2.imwrite(str(out / "degraded" / f"{path.stem}_{case}.png"), bad)
            row = dict(image=path.stem, case=case)
            row["psnr_input"], row["ssim_input"] = scores(clean, bad)
            for mode in ("adaptive", "fixed"):
                result, _, log = enhance(bad, mode)
                row[f"psnr_{mode}"], row[f"ssim_{mode}"] = scores(clean, result)
                row[f"time_{mode}"] = log["seconds"]
                if mode == "adaptive":
                    row["stages"] = "+".join(log["stages"])
            rows.append(row)
    if not rows:
        print("No images found.")
        return
    with open(out / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'case':<16}{'SSIM in':>9}{'adaptive':>10}{'fixed':>8}{'PSNR in':>10}{'adaptive':>10}{'fixed':>8}")
    for case in list(CASES) + ["ALL"]:
        group = [r for r in rows if case in ("ALL", r["case"])]
        mean = lambda key: np.mean([r[key] for r in group])
        print(f"{case:<16}{mean('ssim_input'):>9.3f}{mean('ssim_adaptive'):>10.3f}{mean('ssim_fixed'):>8.3f}"
              f"{mean('psnr_input'):>10.2f}{mean('psnr_adaptive'):>10.2f}{mean('psnr_fixed'):>8.2f}")


if __name__ == "__main__":
    main()
