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
# machine_learning/models/models/yolo/yolo_script.py
#  ^[3]  ^[2]   ^[1]  ^[0] (filename)
PROJECT_ROOT = _THIS_FILE.parents[4]          # …/mine-detection

TRAINING_DATA_DIR = (
    PROJECT_ROOT / "machine_learning" / "cut-pipeline" / "images" / "training_data_for_vision_model"
)
COCO_ANNOTATIONS  = (
    PROJECT_ROOT / "machine_learning" / "cut-pipeline" / "images" / "coco_annotations" / "coco_annotations.json"
)
# Ultralytics resolves labels by replacing 'images' with 'labels' in the path,
# so this must mirror TRAINING_DATA_DIR with that substitution.
LABELS_DIR = (
    PROJECT_ROOT / "machine_learning" / "cut-pipeline" / "labels" / "training_data_for_vision_model"
)

DATASET_YAML_PATH   = PROJECT_ROOT / "machine_learning" / "models" / "runs" / "dataset.yaml"
COMPILED_MODELS_DIR = PROJECT_ROOT / "compiled_models" / "yolo"
RUNS_DIR            = str(PROJECT_ROOT / "machine_learning" / "models" / "runs")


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
# Augmentation / hyper-parameter overrides
# ---------------------------------------------------------------------------

MINE_HYPERPARAMS: dict = {
    # --- Learning rate schedule ---
    "lr0":           0.005,
    "lrf":           0.01,
    "warmup_epochs": 3,

    # --- Regularisation ---
    "weight_decay": 0.0005,
    "dropout":      0.0,

    # --- Loss weights ---
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,

    # --- Augmentation ---
    "mosaic":      1.0,
    "mixup":       0.15,
    "copy_paste":  0.3,
    "degrees":     45.0,
    "scale":       0.6,
    "translate":   0.1,
    "fliplr":      0.5,
    "flipud":      0.5,
    "hsv_h":       0.015,
    "hsv_s":       0.7,
    "hsv_v":       0.4,
    "perspective": 0.0002,
    "shear":       2.0,
}


# ---------------------------------------------------------------------------
# COCO → YOLO label conversion
# ---------------------------------------------------------------------------

def coco_to_yolo_labels(
    annotations_path: Path,
    images_dir:       Path,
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
        log.warning(
            "COCO annotations not found at %s — using default class list", annotations_path
        )
        return ["butterfly_mine"]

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

            # COCO bbox: [x_top_left, y_top_left, width, height]
            x, y, w, h = ann["bbox"]
            x_center = (x + w / 2) / img_w
            y_center  = (y + h / 2) / img_h
            w_norm    = w / img_w
            h_norm    = h / img_h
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

def build_dataset_yaml(
    images_dir:  Path,
    labels_dir:  Path,
    class_names: list[str],
    output_path: Path,
) -> Path:
    """
    Write an Ultralytics-compatible dataset YAML.

    Ultralytics resolves labels by replacing 'images' with 'labels' in the
    images path — labels_dir must mirror images_dir with that substitution,
    which LABELS_DIR already does.
    """
    data = {
        "path":  str(images_dir.parent),  # dataset root
        "train": images_dir.name,         # relative to 'path'
        "val":   images_dir.name,         # same folder; no separate val split
        "nc":    len(class_names),
        "names": class_names,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    log.info("Dataset YAML written → %s", output_path)
    log.info("  images : %s", images_dir)
    log.info("  labels : %s", labels_dir)
    return output_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_images(folder: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    return sum(1 for p in folder.rglob("*") if p.suffix.lower() in exts)


def copy_best_model(run_dir: Path, dest: Path) -> None:
    candidates = sorted(run_dir.rglob("best.pt"))
    if not candidates:
        log.warning("best.pt not found under %s", run_dir)
        return

    src = candidates[-1]
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest / "best.pt")
    log.info("Best model saved → %s", dest / "best.pt")

    ts = time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(src, dest / f"best_{ts}.pt")


# ---------------------------------------------------------------------------
# Core pipeline steps
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> tuple[Path, YOLO]:
    images_dir  = Path(args.images_dir)
    annotations = Path(args.annotations)

    log.info("--- Dataset ---")
    log.info("  images      : %s  (%d files)", images_dir, count_images(images_dir))
    log.info("  annotations : %s", annotations)

    class_names  = coco_to_yolo_labels(annotations, images_dir, LABELS_DIR)
    dataset_yaml = build_dataset_yaml(
        images_dir,
        LABELS_DIR,
        class_names,
        DATASET_YAML_PATH,
    )

    log.info("Loading model: %s", args.model)
    model = YOLO(args.model)

    train_kwargs = dict(
        data        = str(dataset_yaml),
        epochs      = args.epochs,
        imgsz       = args.imgsz,
        batch       = args.batch,
        device      = args.device or None,
        workers     = args.workers,
        patience    = args.patience,
        freeze      = args.freeze,
        project     = RUNS_DIR,
        name        = args.name,
        exist_ok    = True,
        seed        = args.seed,
        plots       = not args.no_plots,
        conf        = args.conf_thres,
        iou         = args.iou_thres,
        save        = True,
        save_period = 10,
        verbose     = True,
        **MINE_HYPERPARAMS,
    )

    log.info("--- Training config ---")
    for k, v in train_kwargs.items():
        log.info("  %-20s = %s", k, v)

    log.info("Starting training …")
    results  = model.train(**train_kwargs)
    run_dir  = (
        Path(results.save_dir)
        if hasattr(results, "save_dir")
        else Path(RUNS_DIR) / args.name
    )
    log.info("Training complete. Run dir: %s", run_dir)
    return run_dir, model


def evaluate(model, args: argparse.Namespace, split: str = "val") -> None:
    log.info("--- Evaluation on '%s' ---", split)
    try:
        metrics = model.val(
            data    = str(DATASET_YAML_PATH),
            split   = split,
            imgsz   = args.imgsz,
            conf    = args.conf_thres,
            iou     = args.iou_thres,
            device  = args.device or None,
            plots   = not args.no_plots,
            verbose = True,
        )
        log.info("mAP@50    : %.4f", metrics.box.map50)
        log.info("mAP@50-95 : %.4f", metrics.box.map)
        log.info("Precision : %.4f", metrics.box.mp)
        log.info("Recall    : %.4f", metrics.box.mr)
    except Exception as exc:
        log.warning("Evaluation failed: %s", exc)


def export_model(model, fmt: str, output_dir: Path) -> None:
    log.info("Exporting model → %s", fmt)
    try:
        export_path = model.export(format=fmt)
        if export_path:
            shutil.copy2(export_path, output_dir / Path(export_path).name)
            log.info("Exported → %s", output_dir / Path(export_path).name)
    except Exception as exc:
        log.warning("Export failed: %s", exc)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="YOLO11 fine-tuning for PFM-1 butterfly mine detection"
    )

    # Paths (defaults from constants at top of file)
    p.add_argument(
        "--images-dir",
        default=str(TRAINING_DATA_DIR),
        help=f"Folder with training images (default: {TRAINING_DATA_DIR})",
    )
    p.add_argument(
        "--annotations",
        default=str(COCO_ANNOTATIONS),
        help=f"COCO JSON annotations file (default: {COCO_ANNOTATIONS})",
    )
    p.add_argument(
        "--output",
        default=str(COMPILED_MODELS_DIR),
        help=f"Where to save the final model (default: {COMPILED_MODELS_DIR})",
    )

    # Model
    p.add_argument(
        "--model",
        default="yolo11s.pt",
        choices=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"],
        help="Pretrained YOLO11 checkpoint",
    )

    # Training
    p.add_argument("--epochs",        type=int,   default=20)
    p.add_argument("--imgsz",         type=int,   default=512)
    p.add_argument("--batch",         type=int,   default=-1)
    p.add_argument("--device",        default="")
    p.add_argument("--workers",       type=int,   default=8)
    p.add_argument("--patience",      type=int,   default=20)
    p.add_argument("--freeze",        type=int,   default=10)
    p.add_argument("--conf-thres",    type=float, default=0.25)
    p.add_argument("--iou-thres",     type=float, default=0.45)
    p.add_argument("--name",          default="yolo11_mine")
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument(
        "--export-format",
        default=None,
        choices=["onnx", "openvino", "tflite", "engine", None],
    )
    p.add_argument("--no-plots", action="store_true")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args  = parse_args()
    start = time.time()

    run_dir, trained_model = train(args)

    evaluate(trained_model, args, split="val")

    output_dir = Path(args.output).expanduser().resolve()
    copy_best_model(run_dir, output_dir)

    if args.export_format:
        best_pt = output_dir / "best.pt"
        if best_pt.exists():
            export_model(YOLO(str(best_pt)), args.export_format, output_dir)
        else:
            log.warning("best.pt not found; skipping export.")

    elapsed = time.time() - start
    log.info("Done in %.1f s (%.1f min)", elapsed, elapsed / 60)
    log.info("Model dir: %s", output_dir)


if __name__ == "__main__":
    main()