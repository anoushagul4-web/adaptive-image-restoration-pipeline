# Adaptive Image Enhancement and Restoration (COMP-342 CCP)

Classical image processing only; no deep learning.

## Setup (Ubuntu)
    python3 -m venv .venv
    source .venv/bin/activate
    pip install opencv-python numpy scikit-image matplotlib

## Run
    python enhance.py photo.jpg             # one image
    python enhance.py images/               # whole folder
    python enhance.py images/ --mode fixed  # baseline for comparison
    python evaluate.py clean_images/        # PSNR/SSIM on synthetic degradations

Results are saved in results/<name>_<mode>/: original, each stage, final,
side-by-side comparison and log.json (measurements, decisions, parameters, runtime).

## Pipeline
analyse -> denoise -> dehaze -> light/contrast -> sharpen (each only if detected)

## Known limitations
- Blur is not reliably restored: unsharp masking cannot recover lost detail.
- Haze detection can misfire on pale scenes, and dehazing can fail on large bright skies.
- Thresholds were set using a few sample images; check them on your own dataset.
