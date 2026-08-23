import argparse
import json
import logging
import shutil
import sys
import time
import yaml

from collections import defaultdict
from pathlib import Path
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------

_THIS_FILE   = Path(__file__).resolve()
#  ^[3]  ^[2]   ^[1]  ^[0] (filename)
PROJECT_ROOT = _THIS_FILE.parents[1]          # …/mine-detection

# Raw real test data (external — never modified)
REAL_IMAGES_DIR_SRC = Path("C:/Users/peter/Downloads/rec8/images/default") #Change this
REAL_ANNOTATIONS    = Path("C:/Users/peter/Downloads/rec8/annotations/instances_default.json") #Change this

# Mirrored inside the project so Ultralytics' images→labels substitution works
REAL_EVAL_ROOT      = PROJECT_ROOT / "machine_learning" / "cut-pipeline" / "eval_real"
REAL_IMAGES_DIR     = REAL_EVAL_ROOT / "images" / "default"
REAL_LABELS_DIR     = REAL_EVAL_ROOT / "labels" / "default"

# Model, YAML, results
BEST_MODEL_PATH     = PROJECT_ROOT / "compiled_models" / "yolo" / "best.pt"
EVAL_DATASET_YAML   = PROJECT_ROOT / "machine_learning" / "models" / "runs" / "eval_real_dataset.yaml"
RUNS_DIR            = str(PROJECT_ROOT / "machine_learning" / "models" / "runs")
EVAL_RESULTS_DIR    = PROJECT_ROOT / "machine_learning" / "models" / "runs" / "eval_real"


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Image mirroring
# ---------------------------------------------------------------------------

def mirror_images(src_dir: Path, dst_dir: Path) -> None:
    """
    Copy real images into the project eval folder so that Ultralytics'
    images/labels path substitution resolves correctly.
    Skips files that are already present.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    exts   = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    copied = 0
    for src in src_dir.iterdir():
        if src.suffix.lower() not in exts:
            continue
        dst = dst_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
            copied += 1

    already = sum(1 for p in dst_dir.iterdir() if p.suffix.lower() in exts) - copied
    log.info(
        "Images mirrored into project: %d copied, %d already present",
        copied, already,
    )


# ---------------------------------------------------------------------------
# COCO → YOLO label conversion
# ----------------------------------------------------------------------
# ----

def coco_to_yolo_labels(
    annotations_path: Path,
    labels_dir:       Path,
) -> list[str]:
    """
    Convert COCO JSON annotations to YOLO .txt label files.

    YOLO label format (one line per box):
        <class_idx> <x_center> <y_center> <width> <height>
    All values normalised to [0, 1].

    Returns the ordered list of class names.
    """
    if not annotations_path.exists():
        log.error("COCO annotations not found at %s", annotations_path)
        sys.exit(1)

    with open(annotations_path) as f:
        coco = json.load(f)

    categories    = sorted(coco.get("categories", []), key=lambda c: c["id"])
    class_names   = [c["name"] for c in categories] or ["butterfly_mine"]
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(categories)}

    id_to_image: dict = {img["id"]: img for img in coco.get("images", [])}

    anns_by_image: dict = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_image[ann["image_id"]].append(ann)

    labels_dir.mkdir(parents=True, exist_ok=True)
    written = skipped = 0

    for img_id, img_info in id_to_image.items():
        img_w = img_info["width"]
        img_h = img_info["height"]
        stem  = Path(img_info["file_name"]).stem

        anns = anns_by_image.get(img_id, [])
        if not anns:
            skipped += 1
            continue

        lines = []
        for ann in anns:
            cat_idx = cat_id_to_idx.get(ann["category_id"])
            if cat_idx is None:
                continue

            x, y, w, h = ann["bbox"]
            x_center   = (x + w / 2) / img_w
            y_center   = (y + h / 2) / img_h
            w_norm     = w / img_w
            h_norm     = h / img_h
            lines.append(
                f"{cat_idx} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
            )

        if lines:
            (labels_dir / (stem + ".txt")).write_text("\n".join(lines))
            written += 1

    log.info(
        "COCO → YOLO conversion: %d labels written, %d images skipped (no annotations)",
        written, skipped,
    )
    log.info("Classes: %s", class_names)
    return class_names


# ---------------------------------------------------------------------------
# Dataset YAML
# ---------------------------------------------------------------------------

def build_eval_yaml(
    images_dir:  Path,
    class_names: list[str],
    output_path: Path,
) -> Path:
    """
    Write a minimal Ultralytics dataset YAML for evaluation only.
    Both train and val point at the mirrored real images folder.
    """
    data = {
        "path":  str(images_dir.parent),  # …/eval_real/images
        "train": images_dir.name,         # default  (unused during eval)
        "val":   images_dir.name,         # default
        "nc":    len(class_names),
        "names": class_names,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    log.info("Eval dataset YAML written → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model: YOLO, args: argparse.Namespace) -> None:
    log.info("--- Running evaluation on real test images ---")
    log.info("  model  : %s", args.model)
    log.info("  images : %s", REAL_IMAGES_DIR)
    log.info("  labels : %s", REAL_LABELS_DIR)

    metrics = model.val(
        data      = str(EVAL_DATASET_YAML),
        split     = "val",
        imgsz     = args.imgsz,
        conf      = args.conf_thres,
        iou       = args.iou_thres,
        device    = args.device or None,
        plots     = True,       # confusion matrix, PR curve, F1 curve
        save_json = True,       # predictions as COCO JSON
        project   = RUNS_DIR,
        name      = "eval_real",
        exist_ok  = True,
        verbose   = True,
    )

    # --- Summary ---
    log.info("")
    log.info("=" * 50)
    log.info("EVALUATION RESULTS — REAL TEST IMAGES")
    log.info("=" * 50)
    log.info("  mAP@50      : %.4f", metrics.box.map50)
    log.info("  mAP@50-95   : %.4f", metrics.box.map)
    log.info("  Precision   : %.4f", metrics.box.mp)
    log.info("  Recall      : %.4f", metrics.box.mr)
    log.info(
        "  F1 (approx) : %.4f",
        2 * metrics.box.mp * metrics.box.mr
        / (metrics.box.mp + metrics.box.mr + 1e-9),
    )
    log.info("=" * 50)

    # Per-class breakdown
    if metrics.box.ap_class_index is not None:
        log.info("Per-class AP@50:")
        for i, cls_idx in enumerate(metrics.box.ap_class_index):
            try:
                name = metrics.names[cls_idx]
            except (KeyError, TypeError):
                name = str(cls_idx)
            log.info("  [%s]  AP@50 = %.4f", name, metrics.box.ap50[i])

    log.info("")
    log.info("Plots + predictions saved → %s", EVAL_RESULTS_DIR)


def run_visualized_predictions(model: YOLO, args: argparse.Namespace) -> None:
    """Save images with predicted bounding boxes drawn on them."""
    log.info("Saving visualized predictions → %s/predictions/", EVAL_RESULTS_DIR)
    model.predict(
        source    = str(REAL_IMAGES_DIR),
        imgsz     = args.imgsz,
        conf      = args.conf_thres,
        iou       = args.iou_thres,
        device    = args.device or None,
        save      = True,
        save_conf = True,
        project   = str(EVAL_RESULTS_DIR),
        name      = "predictions",
        exist_ok  = True,
        verbose   = False,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate trained YOLO11 mine detector on real labeled images"
    )

    p.add_argument(
        "--model",
        default=str(BEST_MODEL_PATH),
        help=f"Path to trained model weights (default: {BEST_MODEL_PATH})",
    )
    p.add_argument(
        "--images-dir-machine_learning",
        default=str(REAL_IMAGES_DIR_SRC),
        help=f"Source folder with real test images (default: {REAL_IMAGES_DIR_SRC})",
    )
    p.add_argument(
        "--annotations",
        default=str(REAL_ANNOTATIONS),
        help=f"COCO JSON for real test images (default: {REAL_ANNOTATIONS})",
    )
    p.add_argument("--imgsz",        type=int,   default=640)
    p.add_argument("--conf-thres",   type=float, default=0.25)
    p.add_argument("--iou-thres",    type=float, default=0.45)
    p.add_argument("--device",       default="")
    p.add_argument(
        "--no-visualize",
        action="store_true",
        help="Skip saving predicted bounding box images",
    )

    return p.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args  = parse_args()
    start = time.time()

    # 1. Verify model exists
    model_path = Path(args.model)
    if not model_path.exists():
        log.error("Model not found at %s — run the training script first.", model_path)
        sys.exit(1)

    # 2. Mirror images into project (so images→labels substitution works)
    mirror_images(Path(args.images_dir_src), REAL_IMAGES_DIR)

    # 3. Convert COCO → YOLO .txt into labels/default/
    class_names = coco_to_yolo_labels(
        Path(args.annotations),
        REAL_LABELS_DIR,
    )

    # 4. Build YAML pointing at the mirrored images folder
    build_eval_yaml(
        REAL_IMAGES_DIR,
        class_names,
        EVAL_DATASET_YAML,
    )

    # 5. Load model
    log.info("Loading model: %s", model_path)
    model = YOLO(str(model_path))

    # 6. Evaluate (mAP, precision, recall, F1, plots)
    evaluate(model, args)

    # 7. Save visualized predictions
    if not args.no_visualize:
        run_visualized_predictions(model, args)

    elapsed = time.time() - start
    log.info("Evaluation complete in %.1f s (%.1f min)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()