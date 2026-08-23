#!/usr/bin/env python3
"""
CUT (Contrastive Unpaired Translation) Training Pipeline
Synthetic landmine renders (Blender) -> Real-world grass imagery

Usage:
    python train_cut_landmine.py --setup          # Prepare dataset structure (trainA/trainB only)
    python train_cut_landmine.py --train          # Train CUT model
    python train_cut_landmine.py --translate      # Translate SYNTHETIC_DIR -> detector_ready/
    python train_cut_landmine.py --export         # Pair translated images with YOLO labels DEPRECATED
    python train_cut_landmine.py --full-pipeline  # All four steps

Prerequisites:
    git clone https://github.com/taesungp/contrastive-unpaired-translation
    pip install torch torchvision dominate visdom
"""

import os
import sys
import shutil
import argparse
import subprocess
from pathlib import Path
from PIL import Image
import random


_PIPE_DIR    = Path(__file__).resolve().parent          # ...\machine_learning\cut-pipeline
PROJECT_ROOT = _PIPE_DIR.parent.parent                  # ...\mine-detection


# Root of the cloned CUT repository
CUT_REPO = _PIPE_DIR / "CUT"

# Raw source data — never modified by this script
SYNTHETIC_DIR  = Path("C:/Users/peter/Downloads/output/output/images") # Change this
REAL_GRASS_DIR = Path("L:/Aufnahmen/GAN_Videos/GAN_Grass_pov_hip") # Change this

# Pipeline directories
DATASET_DIR        = _PIPE_DIR / "images" / "landmine_synth2real"
CHECKPOINTS_DIR    = _PIPE_DIR / "checkpoints"
DETECTOR_READY_DIR = _PIPE_DIR / "images" / "detector_ready"   # output of --translate

EXPERIMENT_NAME = "landmine_synth2real_cut"

# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

TRAIN_CONFIG = {
    "model":    "cut",
    "CUT_mode": "CUT",

    "load_size": 286,
    "crop_size": 256,

    "n_epochs":       200,
    "n_epochs_decay": 200,
    "batch_size":     1,

    "netG": "resnet_9blocks",
    "netD": "basic",

    "nce_layers": "0,4,8,12,16",

    "lambda_GAN": 1.0,
    "lambda_NCE": 1.0,

    "lr":    2e-4,
    "beta1": 0.5,

    "display_freq":    400,
    "save_epoch_freq": 50,
    "gpu_ids":         "0",
    "num_threads":     4,
    "preprocess":      "resize_and_crop",
    "no_flip":         False,
}

# ─────────────────────────────────────────────────────────────────────────────
# INTERNAL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _abs(p: Path) -> Path:
    """Resolve a Path to absolute.  All configured paths are already absolute;
    this guards against relative paths that might arrive via the CLI."""
    return p.resolve()


def _make_env(cut_repo: Path) -> dict:
    """Build subprocess environment with the CUT repo root on PYTHONPATH."""
    env      = os.environ.copy()
    repo_abs = str(_abs(cut_repo))
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo_abs + (os.pathsep + existing if existing else "")
    return env


def _ensure_dir(p: Path) -> Path:
    """Create directory (and parents) if it does not exist; return resolved path."""
    p = _abs(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _count_images(folder: Path) -> int:
    folder = _abs(folder)
    if not folder.exists():
        return 0
    return sum(
        1 for p in folder.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    )


def _image_paths(folder: Path):
    """Return sorted list of image Paths found recursively inside folder."""
    return sorted(
        p for p in _abs(folder).rglob("*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    )

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 -- dataset setup
# Builds trainA / trainB for --train.  --translate manages testA itself.
# ─────────────────────────────────────────────────────────────────────────────

def prepare_dataset(
    synthetic_dir:  Path  = SYNTHETIC_DIR,
    real_grass_dir: Path  = REAL_GRASS_DIR,
    dataset_dir:    Path  = DATASET_DIR,
    val_fraction:   float = 0.1,
    tile_real:      bool  = True,
    tile_size:      int   = 256,
) -> None:
    """
    Build the CUT dataset layout:

        dataset_dir/
            trainA/   <- synthetic renders  (domain A)
            trainB/   <- real grass tiles   (domain B)
            testA/    <- placeholder; freshly populated by --translate at runtime
            testB/    <- always empty; required by CUT's unaligned_dataset loader
    """
    print("=" * 60)
    print("STEP 1  Preparing CUT dataset  (trainA / trainB)")
    print("=" * 60)

    dataset_dir = _ensure_dir(dataset_dir)
    for split in ["trainA", "trainB", "testA", "testB"]:
        _ensure_dir(dataset_dir / split)

    # synthetic -> trainA (small held-out slice goes to testA as a fallback)
    synth_images = _image_paths(synthetic_dir)
    if not synth_images:
        print(f"  [WARN] No synthetic images found in {synthetic_dir}")
    else:
        random.shuffle(synth_images)
        n_val = max(1, int(len(synth_images) * val_fraction))
        _copy_images(synth_images[n_val:], dataset_dir / "trainA", "trainA (synthetic)")
        _copy_images(synth_images[:n_val], dataset_dir / "testA",  "testA  (synthetic backup)")

    # real grass -> trainB
    real_images = _image_paths(real_grass_dir)
    if not real_images:
        print(f"  [WARN] No real grass images found in {real_grass_dir}")
    else:
        if tile_real:
            _tile_images(real_images, dataset_dir / "trainB", tile_size, "trainB (real, tiled)")
        else:
            _copy_images(real_images, dataset_dir / "trainB", "trainB (real)")

    print()
    for split in ["trainA", "trainB", "testA", "testB"]:
        n = _count_images(dataset_dir / split)
        print(f"  {split:8s}  {n:5d} images")
    print(f"\n  Dataset written to: {dataset_dir}\n")


def _copy_images(src_list, dst_dir: Path, label: str = ""):
    print(f"  Copying {len(src_list)} images -> {label}")
    for src in src_list:
        try:
            Image.open(src).convert("RGB").save(
                dst_dir / (src.stem + ".jpg"), "JPEG", quality=95
            )
        except Exception as e:
            print(f"    [skip] {src.name}: {e}")


def _tile_images(src_list, dst_dir: Path, tile_size: int, label: str = ""):
    print(f"  Tiling {len(src_list)} images ({tile_size}px) -> {label}")
    count = 0
    for src in src_list:
        try:
            img = Image.open(src).convert("RGB")
            W, H = img.size
            for row in range(0, H - tile_size + 1, tile_size):
                for col in range(0, W - tile_size + 1, tile_size):
                    patch = img.crop((col, row, col + tile_size, row + tile_size))
                    patch.save(
                        dst_dir / f"{src.stem}_r{row:04d}_c{col:04d}.jpg",
                        "JPEG", quality=95
                    )
                    count += 1
        except Exception as e:
            print(f"    [skip] {src.name}: {e}")
    print(f"    -> {count} tiles created")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 -- training
# ─────────────────────────────────────────────────────────────────────────────

def train(
    cut_repo:        Path = CUT_REPO,
    dataset_dir:     Path = DATASET_DIR,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    experiment_name: str  = EXPERIMENT_NAME,
    config:          dict = None,
    resume_epoch:    int  = None,
) -> None:
    if config is None:
        config = TRAIN_CONFIG

    print("=" * 60)
    print("STEP 2  Training CUT model")
    print("=" * 60)

    dataset_dir_abs     = _abs(dataset_dir)
    checkpoints_dir_abs = _abs(checkpoints_dir)
    train_script        = _abs(cut_repo) / "train.py"

    if not train_script.exists():
        sys.exit(
            f"ERROR: {train_script} not found.\n"
            "Clone the CUT repo first:\n"
            "  git clone https://github.com/taesungp/contrastive-unpaired-translation"
        )

    cmd = [
        sys.executable, str(train_script),
        "--dataroot",         str(dataset_dir_abs),
        "--name",             experiment_name,
        "--checkpoints_dir",  str(checkpoints_dir_abs),
        "--model",            config["model"],
        "--CUT_mode",         config["CUT_mode"],
        "--load_size",        str(config["load_size"]),
        "--crop_size",        str(config["crop_size"]),
        "--n_epochs",         str(config["n_epochs"]),
        "--n_epochs_decay",   str(config["n_epochs_decay"]),
        "--batch_size",       str(config["batch_size"]),
        "--netG",             config["netG"],
        "--netD",             config["netD"],
        "--nce_layers",       config["nce_layers"],
        "--lambda_GAN",       str(config["lambda_GAN"]),
        "--lambda_NCE",       str(config["lambda_NCE"]),
        "--lr",               str(config["lr"]),
        "--beta1",            str(config["beta1"]),
        "--display_freq",     str(config["display_freq"]),
        "--save_epoch_freq",  str(config["save_epoch_freq"]),
        "--gpu_ids",          config["gpu_ids"],
        "--num_threads",      str(config["num_threads"]),
        "--preprocess",       config["preprocess"],
        "--direction",        "AtoB",
        "--input_nc",         "3",
        "--output_nc",        "3",
        "--dataset_mode",     "unaligned",
        "--display_id",       "-1",
        "--max_dataset_size", "400",
    ]

    if config.get("no_flip"):
        cmd.append("--no_flip")
    if resume_epoch is not None:
        cmd += ["--continue_train", "--epoch_count", str(resume_epoch)]

    print("  Command:", " ".join(cmd))
    print()

    result = subprocess.run(cmd, env=_make_env(cut_repo))
    if result.returncode != 0:
        sys.exit(f"Training failed with exit code {result.returncode}")

    print(f"\n  Training complete.  Checkpoints -> {checkpoints_dir_abs / experiment_name}\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 -- translate
#
# Flow:
#   1. Read all images directly from SYNTHETIC_DIR  (raw Blender renders)
#   2. Stage them into dataset_dir/testA            (CUT inference inbox)
#   3. Ensure dataset_dir/testB exists and is empty (CUT loader requirement)
#   4. Run CUT test.py                              (G: synthetic -> realistic)
#   5. Copy fake_B output to DETECTOR_READY_DIR     (final destination)
#   6. Clean up testA staging area
# ─────────────────────────────────────────────────────────────────────────────

def translate(
    cut_repo:           Path = CUT_REPO,
    synthetic_dir:      Path = SYNTHETIC_DIR,
    dataset_dir:        Path = DATASET_DIR,
    checkpoints_dir:    Path = CHECKPOINTS_DIR,
    experiment_name:    str  = EXPERIMENT_NAME,
    detector_ready_dir: Path = DETECTOR_READY_DIR,
    epoch:              str  = "latest",
    crop_size:          int  = None,
) -> None:
    """
    Translate every image in SYNTHETIC_DIR using the trained CUT generator
    and write photorealistic results to DETECTOR_READY_DIR.

    SYNTHETIC_DIR   ->  [CUT generator]  ->  DETECTOR_READY_DIR
    (Blender renders)                         (photorealistic style)
    """
    print("=" * 60)
    print("STEP 3  Translating synthetic images -> photorealistic")
    print(f"  Input  : {_abs(synthetic_dir)}")
    print(f"  Output : {_abs(detector_ready_dir)}")
    print("=" * 60)

    test_script         = _abs(cut_repo) / "test.py"
    dataset_dir_abs     = _abs(dataset_dir)
    checkpoints_dir_abs = _abs(checkpoints_dir)
    detector_ready_abs  = _ensure_dir(detector_ready_dir)

    if not test_script.exists():
        sys.exit(f"ERROR: {test_script} not found.")

    # 1. Collect source images from SYNTHETIC_DIR
    src_images = _image_paths(synthetic_dir)
    if not src_images:
        sys.exit(
            f"ERROR: No images found in {_abs(synthetic_dir)}.\n"
            "Check that SYNTHETIC_DIR points to your Blender renders."
        )
    print(f"  Found {len(src_images)} synthetic images to translate")

    # 2. Stage into dataset_dir/testA (clear leftovers from any previous run first)
    testA_dir = _ensure_dir(dataset_dir_abs / "testA")
    for old in testA_dir.iterdir():
        if old.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
            old.unlink()

    print(f"  Staging {len(src_images)} images into testA ...")
    for src in src_images:
        try:
            Image.open(src).convert("RGB").save(
                testA_dir / (src.stem + ".jpg"), "JPEG", quality=95
            )
        except Exception as e:
            print(f"    [skip] {src.name}: {e}")

    n_staged = _count_images(testA_dir)
    if n_staged == 0:
        sys.exit("ERROR: No images were staged into testA. Check source files.")
    print(f"  Staged {n_staged} images -> {testA_dir}")

    # 3. Ensure empty testB (CUT's unaligned_dataset always checks for it)
    _ensure_dir(dataset_dir_abs / "testB")

    # 4. Run CUT test.py
    #    Raw output lands at: <cut_results_tmp>/<name>/test_<epoch>/images/fake_B/
    cut_results_tmp = _ensure_dir(dataset_dir_abs / "_cut_results_tmp")

    cmd = [
        sys.executable, str(test_script),
        "--dataroot",        str(dataset_dir_abs),
        "--name",            experiment_name,
        "--checkpoints_dir", str(checkpoints_dir_abs),
        "--results_dir",     str(cut_results_tmp),
        "--model",           "cut",
        "--phase",           "test",
        "--epoch",           str(epoch),
        "--direction",       "AtoB",
        "--dataset_mode",    "unaligned",
        "--no_dropout",
        "--preprocess",      "none",       # no random crop at inference time
        "--gpu_ids",         TRAIN_CONFIG["gpu_ids"],
        "--num_test",        str(n_staged),
        "--num_threads",     "0",          # single-threaded -- safer on Windows
        "--serial_batches",               # deterministic ordering
        "--no_flip",                      # no augmentation at inference time
    ]

    if crop_size:
        cmd += ["--crop_size", str(crop_size), "--load_size", str(crop_size)]

    print("\n  Command:", " ".join(cmd))
    print(f"  PYTHONPATH -> {_abs(cut_repo)}\n")

    result = subprocess.run(cmd, env=_make_env(cut_repo))
    if result.returncode != 0:
        sys.exit(f"Inference failed with exit code {result.returncode}")

    # 5. Copy fake_B images to DETECTOR_READY_DIR
    fake_b_dir = cut_results_tmp / experiment_name / f"test_{epoch}" / "images" / "fake_B"
    if not fake_b_dir.exists():
        sys.exit(
            f"ERROR: Expected CUT output at {fake_b_dir} but it does not exist.\n"
            "Check the CUT log above for errors."
        )

    translated = list(fake_b_dir.glob("*.png")) + list(fake_b_dir.glob("*.jpg"))
    print(f"\n  Copying {len(translated)} translated images -> {detector_ready_abs}")
    for img in translated:
        # Strip CUT's "_fake_B" suffix to restore the original filename stem
        shutil.copy2(img, detector_ready_abs / img.name.replace("_fake_B", ""))

    # 6. Clean up temporary testA staging area
    for staged in testA_dir.iterdir():
        if staged.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
            staged.unlink()
    print("  Cleaned up temporary testA staging area")

    print(f"\n  Done.  {len(translated)} translated images in:\n  {detector_ready_abs}\n")

# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def validate_dataset(dataset_dir: Path = DATASET_DIR) -> None:
    print("=" * 60)
    print("VALIDATION  Dataset statistics")
    print("=" * 60)

    dataset_dir = _abs(dataset_dir)
    for split in ["trainA", "trainB", "testA", "testB"]:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            print(f"  {split:8s}  [missing]")
            continue

        images = list(split_dir.glob("*.jpg")) + list(split_dir.glob("*.png"))
        if not images:
            print(f"  {split:8s}  0 images")
            continue

        sample = random.sample(images, min(20, len(images)))
        sizes  = []
        for p in sample:
            try:
                sizes.append(Image.open(p).size)
            except Exception:
                pass

        if sizes:
            widths  = [s[0] for s in sizes]
            heights = [s[1] for s in sizes]
            print(
                f"  {split:8s}  {len(images):5d} images  "
                f"W: {min(widths):4d}-{max(widths):4d}  "
                f"H: {min(heights):4d}-{max(heights):4d}"
            )
        else:
            print(f"  {split:8s}  {len(images):5d} images  (could not read sizes)")
    print()


def check_dependencies(cut_repo: Path = CUT_REPO) -> None:
    print("=" * 60)
    print("CHECKING dependencies")
    print("=" * 60)

    cut_repo_abs = _abs(cut_repo)
    status = "OK" if (cut_repo_abs / "train.py").exists() else "MISSING (clone the repo)"
    print(f"  CUT repo          {status}  ({cut_repo_abs})")

    for module, pip_name in {"torch": "torch", "torchvision": "torchvision",
                              "PIL": "Pillow", "dominate": "dominate"}.items():
        try:
            __import__(module)
            print(f"  {pip_name:15s} OK")
        except ImportError:
            print(f"  {pip_name:15s} MISSING  ->  pip install {pip_name}")

    try:
        import torch
        if torch.cuda.is_available():
            print(f"  CUDA              OK  ({torch.cuda.get_device_name(0)})")
        else:
            print("  CUDA              MISSING  (CPU-only; will be very slow)")
    except ImportError:
        pass
    print()

# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESSING -- pair translated images with YOLO labels
# ─────────────────────────────────────────────────────────────────────────────

def export_for_detector(
    detector_ready_dir:  Path = DETECTOR_READY_DIR,
    original_labels_dir: Path = _PIPE_DIR / "images" / "synthetic_labels",
    output_dir:          Path = _PIPE_DIR / "images" / "yolo_dataset",
) -> None:
    """
    Copy translated images + their original YOLO labels into a combined folder
    ready for training a detection model (e.g. YOLOv8).

    YOLO .txt files must share the same stem as the original synthetic images
    and live in original_labels_dir.

    Output layout:
        output_dir/
            images/   <- translated (photorealistic) images from detector_ready/
            labels/   <- original YOLO .txt bounding-box files
    """
    print("=" * 60)
    print("EXPORT  Pairing translated images with YOLO labels")
    print("=" * 60)

    src_dir = _abs(detector_ready_dir)
    if not src_dir.exists() or _count_images(src_dir) == 0:
        print(f"  [ERROR] No translated images in {src_dir}. Run --translate first.")
        return

    img_out   = _ensure_dir(output_dir / "images")
    label_out = _ensure_dir(output_dir / "labels")

    imgs    = list(src_dir.glob("*.png")) + list(src_dir.glob("*.jpg"))
    matched = missing = 0

    for img_path in imgs:
        label_src = _abs(original_labels_dir) / (img_path.stem + ".txt")
        shutil.copy2(img_path, img_out / img_path.name)
        if label_src.exists():
            shutil.copy2(label_src, label_out / (img_path.stem + ".txt"))
            matched += 1
        else:
            missing += 1

    print(f"  Images exported : {len(imgs)}")
    print(f"  Labels matched  : {matched}")
    if missing:
        print(f"  Labels missing  : {missing}  (images still exported)")
    print(f"\n  YOLO dataset ready at: {_abs(output_dir)}\n")

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="CUT synthetic->real translation pipeline for landmine detection data"
    )
    p.add_argument("--setup",         action="store_true", help="Prepare trainA/trainB dataset")
    p.add_argument("--train",         action="store_true", help="Train the CUT model")
    p.add_argument("--translate",     action="store_true",
                   help="Translate SYNTHETIC_DIR -> detector_ready/")
    p.add_argument("--export",        action="store_true",
                   help="Pair translated images with YOLO labels -> yolo_dataset/")
    p.add_argument("--validate",      action="store_true", help="Print dataset statistics")
    p.add_argument("--check",         action="store_true", help="Check dependencies")
    p.add_argument("--full-pipeline", action="store_true",
                   help="setup -> train -> translate -> export")

    # Path overrides
    p.add_argument("--synthetic-dir",      type=Path, default=SYNTHETIC_DIR,
                   help="Source Blender renders (input for --translate)")
    p.add_argument("--real-grass-dir",     type=Path, default=REAL_GRASS_DIR)
    p.add_argument("--dataset-dir",        type=Path, default=DATASET_DIR)
    p.add_argument("--cut-repo",           type=Path, default=CUT_REPO)
    p.add_argument("--detector-ready-dir", type=Path, default=DETECTOR_READY_DIR,
                   help="Where --translate writes translated images")
    p.add_argument("--checkpoints-dir",    type=Path, default=CHECKPOINTS_DIR)
    p.add_argument("--experiment-name",    type=str,  default=EXPERIMENT_NAME)
    p.add_argument("--labels-dir",         type=Path,
                   default=_PIPE_DIR / "images" / "synthetic_labels")

    # Training overrides
    p.add_argument("--n-epochs",       type=int)
    p.add_argument("--n-epochs-decay", type=int)
    p.add_argument("--crop-size",      type=int, default=256)
    p.add_argument("--batch-size",     type=int, default=1)
    p.add_argument("--gpu-ids",        type=str, default="0")
    p.add_argument("--fast",           action="store_true", help="Use FastCUT")
    p.add_argument("--resume",         type=int, metavar="EPOCH")
    p.add_argument("--epoch",          type=str, default="latest")

    # Dataset / setup options
    p.add_argument("--no-tile",      action="store_true")
    p.add_argument("--tile-size",    type=int,   default=256)
    p.add_argument("--val-fraction", type=float, default=0.1)

    return p.parse_args()


def main():
    args = parse_args()

    if not any([args.setup, args.train, args.translate, args.export,
                args.validate, args.check, args.full_pipeline]):
        print("No action specified. Use --help to see options.")
        print("Quick start:  python train_cut_landmine.py --full-pipeline")
        return

    config = dict(TRAIN_CONFIG)
    if args.n_epochs:       config["n_epochs"]       = args.n_epochs
    if args.n_epochs_decay: config["n_epochs_decay"] = args.n_epochs_decay
    config["crop_size"]  = args.crop_size
    config["load_size"]  = args.crop_size + 30
    config["batch_size"] = args.batch_size
    config["gpu_ids"]    = args.gpu_ids
    if args.fast:
        config["model"]    = "cut"
        config["CUT_mode"] = "FastCUT"

    if args.check or args.full_pipeline:
        check_dependencies(args.cut_repo)

    if args.setup or args.full_pipeline:
        prepare_dataset(
            synthetic_dir=args.synthetic_dir,
            real_grass_dir=args.real_grass_dir,
            dataset_dir=args.dataset_dir,
            val_fraction=args.val_fraction,
            tile_real=not args.no_tile,
            tile_size=args.tile_size,
        )

    if args.validate:
        validate_dataset(args.dataset_dir)

    if args.train or args.full_pipeline:
        train(
            cut_repo=args.cut_repo,
            dataset_dir=args.dataset_dir,
            checkpoints_dir=args.checkpoints_dir,
            experiment_name=args.experiment_name,
            config=config,
            resume_epoch=args.resume,
        )

    if args.translate or args.full_pipeline:
        translate(
            cut_repo=args.cut_repo,
            synthetic_dir=args.synthetic_dir,
            dataset_dir=args.dataset_dir,
            checkpoints_dir=args.checkpoints_dir,
            experiment_name=args.experiment_name,
            detector_ready_dir=args.detector_ready_dir,
            epoch=args.epoch,
            crop_size=args.crop_size if args.crop_size else None,
        )

    if args.export or args.full_pipeline:
        export_for_detector(
            detector_ready_dir=args.detector_ready_dir,
            original_labels_dir=args.labels_dir,
        )


if __name__ == "__main__":
    main()