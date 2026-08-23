"""
Mine-detection dataset pipeline
--------------------------------
Captures RGB images around one or more target objects and generates
matching COCO-format bounding-box annotations, using UnrealCV's
object_mask ground truth to find the visible extent of each object
(handles partial occlusion, e.g. mines buried in grass).

Objects are addressed by friendly name ("landmine_1", "landmine_2", ...)
which is resolved to UnrealCV's actual internal object name via
mine_name_map.json (generated inside the Editor by
generate_mine_name_map.py). Re-run that generator whenever mines are
added, moved, or deleted -- this script will pick up the new map on
its next run.
"""

import os
import re
import json
import math
import numpy as np
from PIL import Image
import unrealcv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NAME_MAP_PATH = r'M:\PyCharm_Projects\mine-detection\mine_name_map.json'

# Which friendly names to capture. None = every mine in the map.
TARGET_FRIENDLY_NAMES = None
CATEGORY_NAME = 'landmine'

RADIUS = 40.0    # cm horizontal distance (very close to the mine)
HEIGHT = 100.0   # cm above the object (high enough to get a top-down view)
YAWS = (0, 90, 180, 270)

CAMERA = 1  # Fusion Camera Actor - camera 0 has a known unrealcv bug (see project notes)

OUT_DIR = r'M:\PyCharm_Projects\mine-detection\captures'
IMG_DIR = os.path.join(OUT_DIR, 'images')
MASK_DIR = os.path.join(OUT_DIR, 'masks')  # kept for debugging; safe to delete afterwards
ANNOTATION_FILE = os.path.join(OUT_DIR, 'annotations_coco.json')

IMG_WIDTH, IMG_HEIGHT = 640, 480  # must match unrealcv.ini Width/Height

MASK_COLOR_TOLERANCE = 10  # allowed per-channel color distance when matching mask pixels

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_name_map(path, friendly_filter=None):
    with open(path, 'r') as f:
        raw = json.load(f)
    if friendly_filter:
        raw = {k: v for k, v in raw.items() if k in friendly_filter}
    # friendly_name -> internal_name (what we actually pass to vget/vset)
    return {friendly: entry['internal_name'] for friendly, entry in raw.items()}


def get_object_location(client, internal_name):
    resp = client.request(f'vget /object/{internal_name}/location')
    return list(map(float, resp.split(' ')))


def get_object_mask_color(client, internal_name):
    """Returns the (r, g, b) color UnrealCV paints this object with in object_mask mode.

    The raw response looks like '(R=55,G=120,B=200,A=255)', not plain
    space-separated numbers, so pull out the digit groups instead of
    splitting on whitespace.
    """
    resp = client.request(f'vget /object/{internal_name}/color')
    nums = [int(n) for n in re.findall(r'\d+', resp)]
    r, g, b = nums[0], nums[1], nums[2]
    return (r, g, b)


def bbox_from_mask(mask_path, target_color, tol=MASK_COLOR_TOLERANCE):
    """Finds the bounding box of pixels matching target_color in the mask image.
    Returns (x0, y0, x1, y1) in pixel coords, or None if the object isn't visible."""
    im = np.array(Image.open(mask_path).convert('RGB'))
    diff = np.abs(im.astype(int) - np.array(target_color)).sum(axis=2)
    ys, xs = np.where(diff <= tol)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(MASK_DIR, exist_ok=True)

    name_map = load_name_map(NAME_MAP_PATH, TARGET_FRIENDLY_NAMES)
    if not name_map:
        raise RuntimeError(
            f'No mines found in {NAME_MAP_PATH}. '
            'Run generate_mine_name_map.py inside the Editor first.'
        )
    print(f'Loaded {len(name_map)} mine(s) from name map.')

    client = unrealcv.Client(('127.0.0.1', 9000))
    client.connect()
    if not client.isconnected():
        raise RuntimeError('Failed to connect to UnrealCV server.')

    coco = {
        "info": {"description": "Synthetic mine detection dataset", "version": "1.0"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": CATEGORY_NAME, "supercategory": "object"}],
    }
    image_id = 0
    ann_id = 0

    # Cache each object's mask color once up front (keyed by friendly name)
    mask_colors = {
        friendly: get_object_mask_color(client, internal)
        for friendly, internal in name_map.items()
    }

    for friendly, internal in name_map.items():
        mx, my, mz = get_object_location(client, internal)
        # Steep downward angle to look down at the ground
        pitch = -math.degrees(math.atan2(HEIGHT, RADIUS))

        for yaw in YAWS:
            rad = math.radians(yaw)
            cx = mx + RADIUS * math.cos(rad)
            cy = my + RADIUS * math.sin(rad)
            cz = mz + HEIGHT

            client.request(f'vset /camera/{CAMERA}/location {cx:.2f} {cy:.2f} {cz:.2f}')
            client.request(f'vset /camera/{CAMERA}/rotation {pitch:.2f} {yaw + 180} 0')

            image_id += 1
            # Use the friendly name for all output filenames/labels --
            # the ugly internal UAID name never has to appear in the dataset.
            img_name = f'{friendly}_{yaw:03d}.png'
            mask_name = f'{friendly}_{yaw:03d}_mask.png'
            img_path = os.path.join(IMG_DIR, img_name)
            mask_path = os.path.join(MASK_DIR, mask_name)

            client.request(f'vget /camera/{CAMERA}/lit {img_path}')
            client.request(f'vget /camera/{CAMERA}/object_mask {mask_path}')

            coco['images'].append({
                "id": image_id,
                "file_name": img_name,
                "width": IMG_WIDTH,
                "height": IMG_HEIGHT,
            })

            bbox = bbox_from_mask(mask_path, mask_colors[friendly])
            if bbox is not None:
                x0, y0, x1, y1 = bbox
                w, h = x1 - x0 + 1, y1 - y0 + 1
                ann_id += 1
                coco['annotations'].append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x0, y0, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                    "segmentation": [],  # add polygon extraction here if you need masks too
                })
                print(f'{img_name}: bbox=({x0},{y0},{w},{h})')
            else:
                print(f'{img_name}: object not visible, no annotation added')

    with open(ANNOTATION_FILE, 'w') as f:
        json.dump(coco, f, indent=2)

    client.disconnect()
    print(f'\nDone. {len(coco["images"])} images, {len(coco["annotations"])} annotations.')
    print(f'Annotations saved to {ANNOTATION_FILE}')


if __name__ == '__main__':
    main()