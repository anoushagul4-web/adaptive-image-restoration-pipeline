"""Adaptive image enhancement and restoration (COMP-342 CCP).

Usage:  python enhance.py IMAGE_OR_FOLDER [--out results] [--mode adaptive|fixed]
Stages: analyse -> denoise -> dehaze -> light/contrast -> sharpen
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

# All tunable settings (record these in your report)
P = dict(
    impulse_thr=0.005,   # fraction of salt-and-pepper pixels that triggers median
    noise_thr=6.0,       # Gaussian noise sigma (grey levels) that triggers bilateral
    haze_thr=0.25,       # mean dark channel above this (with low saturation) = haze
    sat_thr=0.45,        # hazy images have mean saturation below this
    dark_thr=0.35,       # mean lightness below this = under-exposed
    uneven_thr=0.55,     # spread of the background illumination
    contrast_thr=0.56,   # 1st-99th percentile range of L below this = low contrast
    blur_thr=120.0,      # variance of Laplacian below this = blurred
    patch=15, omega=0.85, t_min=0.2, t_min_noisy=0.45,  # dark channel prior
    clahe_clip=2.0, clahe_grid=8,
    gamma_target=0.38,                   # mean lightness aimed for in dark images
    nlm_h=0.55,                           # non-local means strength = nlm_h * noise sigma
    usm_sigma=1.5, usm_amount=0.8,       # unsharp masking
)


def dark_channel(img01):
    kernel = np.ones((P["patch"], P["patch"]), np.uint8)
    return cv2.erode(img01.min(axis=2), kernel)


def impulse_mask(img):
    med = cv2.medianBlur(img, 3)
    diff = np.abs(img.astype(np.int16) - med.astype(np.int16))
    return ((img <= 2) | (img >= 253)) & (diff > 40)


def noise_sigma(gray):
    """Immerkaer noise estimate using only the flatter half of the image."""
    g = gray.astype(np.float64)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    response = np.abs(cv2.filter2D(g, -1, kernel))
    smooth = cv2.GaussianBlur(g, (0, 0), 2)
    grad = np.hypot(cv2.Sobel(smooth, cv2.CV_64F, 1, 0), cv2.Sobel(smooth, cv2.CV_64F, 0, 1))
    flat = (grad <= np.percentile(grad, 50)) & (g > 5) & (g < 250)
    if flat.sum() < 100:
        return 0.0
    return float(np.sqrt(np.pi / 2) * response[flat].mean() / 6)


def analyse(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0] / 255.0
    background = cv2.GaussianBlur(L, (0, 0), max(img.shape[:2]) / 10)
    low, high = np.percentile(background, [5, 95])
    p1, p99 = np.percentile(L, [1, 99])
    m = dict(
        impulse=float(impulse_mask(img).mean()),
        sigma=noise_sigma(gray),
        dark_channel=float(dark_channel(img.astype(np.float32) / 255).mean()),
        saturation=float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1].mean() / 255),
        mean_L=float(L.mean()),
        unevenness=float(high - low),
        contrast=float(p99 - p1),
        sharpness=float(cv2.Laplacian(gray * (255.0 / max(np.percentile(gray, 99), 64)), cv2.CV_64F).var()),
    )
    flags = dict(
        impulse=m["impulse"] > P["impulse_thr"],
        gaussian=m["sigma"] > P["noise_thr"],
        haze=m["dark_channel"] > P["haze_thr"] and m["saturation"] < P["sat_thr"],
        dark=m["mean_L"] < P["dark_thr"],
        uneven=m["unevenness"] > P["uneven_thr"],
        low_contrast=m["contrast"] < P["contrast_thr"],
    )
    if flags["impulse"]:
        # impulses inflate the sigma estimate, so measure again without them
        clean = np.where(impulse_mask(img), cv2.medianBlur(img, 3), img)
        m["sigma"] = noise_sigma(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY))
        flags["gaussian"] = m["sigma"] > P["noise_thr"]
    noisy = flags["impulse"] or flags["gaussian"]
    flags["blur"] = m["sharpness"] < P["blur_thr"] and not noisy and not flags["haze"]
    return m, {k: bool(v) for k, v in flags.items()}


def denoise(img, m, flags):
    if flags["impulse"]:
        # replace only the corrupted values, so clean detail is kept
        img = np.where(impulse_mask(img), cv2.medianBlur(img, 3), img)
    if flags["gaussian"]:
        # non-local means averages similar patches, so it keeps edges better
        h = float(np.clip(P["nlm_h"] * m["sigma"], 5, 25))
        img = cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)
    return img


def guided_filter(guide, src, radius=40, eps=1e-3):
    box = lambda x: cv2.boxFilter(x, -1, (2 * radius + 1, 2 * radius + 1))
    mean_g, mean_s = box(guide), box(src)
    a = (box(guide * src) - mean_g * mean_s) / (box(guide * guide) - mean_g ** 2 + eps)
    b = mean_s - a * mean_g
    return box(a) * guide + box(b)


def dehaze(img, t_min):
    """Dark channel prior. Model: I = J*t + A*(1 - t)."""
    I = img.astype(np.float32) / 255
    dark = dark_channel(I)
    count = max(1, dark.size // 1000)
    brightest = np.argsort(dark.ravel())[-count:]
    A = np.clip(I.reshape(-1, 3)[brightest].mean(axis=0), 0.1, 0.95)
    t = 1 - P["omega"] * dark_channel(I / A)
    gray = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
    t = np.clip(guided_filter(gray, t.astype(np.float32)), t_min, 1)
    J = (I - A) / t[:, :, None] + A
    return (np.clip(J, 0, 1) * 255).astype(np.uint8)


def fix_light(img, flags):
    """Work on L only, so the colour channels a and b are not equalised."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32) / 255
    if flags["uneven"]:
        bg = cv2.GaussianBlur(L, (0, 0), max(L.shape) / 10)
        L = np.clip(L * np.power(bg.mean() / np.maximum(bg, 0.05), 0.5), 0, 1)
    if flags["dark"]:
        gamma = np.clip(np.log(P["gamma_target"]) / np.log(np.clip(L.mean(), 0.02, 0.9)), 0.45, 1.0)
        L = np.power(L, gamma)
    if flags["dark"]:
        # gamma already brightened it: only a capped lift, never a second full stretch
        top = np.percentile(L, 99)
        L = np.clip(L * np.clip(0.8 / max(top, 0.05), 1.0, 1.6), 0, 1)
    elif flags["low_contrast"]:
        low, high = np.percentile(L, [0.5, 99.5])
        L = np.clip((L - low) / max(high - low, 0.25), 0, 1)
    L8 = (L * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=P["clahe_clip"], tileGridSize=(P["clahe_grid"],) * 2)
    # blend with CLAHE to limit over-enhancement
    weight = 0.0 if flags["gaussian"] else (0.1 if flags["dark"] else 0.35)  # CLAHE would amplify leftover grain
    lab[:, :, 0] = cv2.addWeighted(clahe.apply(L8), weight, L8, 1 - weight, 0)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sharpen(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    blurred = cv2.GaussianBlur(L, (0, 0), P["usm_sigma"])
    lab[:, :, 0] = np.clip(L + P["usm_amount"] * (L - blurred), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance(img, mode="adaptive"):
    start = time.perf_counter()
    measures, flags = analyse(img)
    if mode == "fixed":  # comparison baseline: every stage on every image
        flags = {k: True for k in flags}
    stages, out = [], img
    if flags["impulse"] or flags["gaussian"]:
        out = denoise(out, measures, flags)
        stages.append(("denoise", out))
    if flags["haze"]:
        out = dehaze(out, P["t_min_noisy"] if flags["gaussian"] else P["t_min"])
        stages.append(("dehaze", out))
    if flags["dark"] or flags["uneven"] or flags["low_contrast"]:
        out = fix_light(out, flags)
        stages.append(("light", out))
        sigma = noise_sigma(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))
        if flags["dark"] and sigma > P["noise_thr"]:
            out = denoise(out, dict(sigma=sigma), dict(impulse=False, gaussian=True))
            stages.append(("denoise_after_light", out))
            flags["blur"] = False  # sharpening would bring the noise back
    if flags["blur"]:
        out = sharpen(out)
        stages.append(("sharpen", out))
    log = dict(mode=mode, measures=measures, detected=flags,
               stages=[name for name, _ in stages], parameters=P,
               seconds=round(time.perf_counter() - start, 3))
    return out, stages, log


def main():
    ap = argparse.ArgumentParser(description="Adaptive image enhancement")
    ap.add_argument("input", help="image file or folder")
    ap.add_argument("--out", default="results")
    ap.add_argument("--mode", choices=["adaptive", "fixed"], default="adaptive")
    args = ap.parse_args()
    src = Path(args.input)
    types = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in types) if src.is_dir() else [src]
    for path in files:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"Could not read {path}")
            continue
        out, stages, log = enhance(img, args.mode)
        folder = Path(args.out) / f"{path.stem}_{args.mode}"
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "0_original.png"), img)
        for i, (name, result) in enumerate(stages, 1):
            cv2.imwrite(str(folder / f"{i}_{name}.png"), result)
        cv2.imwrite(str(folder / "final.png"), out)
        cv2.imwrite(str(folder / "comparison.png"), np.hstack([img, out]))
        (folder / "log.json").write_text(json.dumps(log, indent=2))
        print(f"{path.name}: {log['stages'] or 'no change needed'} ({log['seconds']} s) -> {folder}")


if __name__ == "__main__":
    main()
