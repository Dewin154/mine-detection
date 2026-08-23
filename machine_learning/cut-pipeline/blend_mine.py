from pathlib import Path

import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# PATHS  – mirrored from train_cut_landmine.py
# ─────────────────────────────────────────────────────────────────────────────

_THIS_FILE   = Path(__file__).resolve()
_PIPE_DIR    = _THIS_FILE.parent                    # …/mine-detection/machine_learning/cut-pipeline
PROJECT_ROOT = _PIPE_DIR.parent.parent              # …/mine-detection

DETECTOR_READY_DIR = _PIPE_DIR / "images" / "detector_ready"
SYNTHETIC_DIR      = Path("C:/Users/peter/Downloads/output/output/images") # Change this
MASKS_DIR          = Path("C:/Users/peter/Downloads/output/output/gan_masks") # Change this
OUTPUT_DIR         = _PIPE_DIR / "images" / "training_data_for_vision_model"

# ─────────────────────────────────────────────────────────────────────────────
# COMPOSITE LOGIC
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def _image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _find_mask(stem: str, masks_dir: Path) -> Path | None:
    """
    Try to find a mask for a given image stem.

    Blender renders are named  000454.png  → stem  000454
    Masks are named            mask_0454.png → strip leading zeros differ.

    Strategy: exact stem match first, then stem with 'mask_' prefix,
    then numeric suffix comparison (handles zero-padding differences).
    """
    for ext in IMAGE_EXTS:
        # exact
        candidate = masks_dir / (stem + ext)
        if candidate.exists():
            return candidate
        # mask_ prefix
        candidate = masks_dir / ("mask_" + stem + ext)
        if candidate.exists():
            return candidate

    # numeric fallback: compare integer value of trailing digits
    digits = "".join(c for c in stem if c.isdigit())
    if digits:
        target_num = int(digits)
        for p in masks_dir.iterdir():
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            p_digits = "".join(c for c in p.stem if c.isdigit())
            if p_digits and int(p_digits) == target_num:
                return p

    return None


def composite(
    source_path: Path,
    target_path: Path,
    mask_path:   Path,
    output_path: Path,
) -> None:
    """Paste the mine region from *source* onto *target* guided by *mask*."""
    source = cv2.imread(str(source_path))
    target = cv2.imread(str(target_path))
    mask   = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if source is None:
        raise FileNotFoundError(f"Source not found: {source_path}")
    if target is None:
        raise FileNotFoundError(f"Target not found: {target_path}")
    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    h, w = source.shape[:2]
    target_resized = cv2.resize(target, (w, h))
    mask_resized   = cv2.resize(mask,   (w, h))

    _, binary_mask    = cv2.threshold(mask_resized, 127, 255, cv2.THRESH_BINARY)
    mask_norm         = binary_mask.astype(np.float32) / 255.0
    mask_3d           = np.repeat(mask_norm[:, :, np.newaxis], 3, axis=2)

    mine_part       = source.astype(np.float32) * mask_3d
    background_part = target_resized.astype(np.float32) * (1.0 - mask_3d)
    output          = np.clip(mine_part + background_part, 0, 255).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), output)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    backgrounds = {p.stem: p for p in _image_paths(DETECTOR_READY_DIR)}
    sources     = {p.stem: p for p in _image_paths(SYNTHETIC_DIR)}

    if not backgrounds:
        raise RuntimeError(f"No images found in DETECTOR_READY_DIR: {DETECTOR_READY_DIR}")
    if not sources:
        raise RuntimeError(f"No images found in SYNTHETIC_DIR: {SYNTHETIC_DIR}")

    matched = skipped_no_bg = skipped_no_mask = 0

    for stem, source_path in sources.items():
        # 1. find matching translated background
        if stem not in backgrounds:
            print(f"  [skip – no background] {stem}")
            skipped_no_bg += 1
            continue

        # 2. find matching mask
        mask_path = _find_mask(stem, MASKS_DIR)
        if mask_path is None:
            print(f"  [skip – no mask]       {stem}")
            skipped_no_mask += 1
            continue

        target_path = backgrounds[stem]
        output_path = OUTPUT_DIR / (stem + ".png")

        try:
            composite(source_path, target_path, mask_path, output_path)
            matched += 1
        except Exception as exc:
            print(f"  [error] {stem}: {exc}")

    print()
    print(f"  Composited : {matched}")
    print(f"  No background (run --translate first?) : {skipped_no_bg}")
    print(f"  No mask      : {skipped_no_mask}")
    print(f"  Output dir   : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()