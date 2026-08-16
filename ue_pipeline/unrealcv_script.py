"""
Mine-detection dataset pipeline
--------------------------------
Captures RGB images around one or more target objects and generates
matching COCO-format bounding-box annotations, using UnrealCV's
object_mask ground truth to find the visible extent of each object
(handles partial occlusion, e.g. mines buried in grass).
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

# One entry per object you want annotated. Add more UAIDs here to scale up.
TARGET_OBJECTS = [
    'StaticMeshActor_UAID_E0D55E495BCE99F802_1728220311',
]
CATEGORY_NAME = 'landmine'

RADIUS = 150.0   # cm horizontal distance to the object
HEIGHT = 100.0   # cm above the object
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

def get_object_location(client, obj_name):
    resp = client.request(f'vget /object/{obj_name}/location')
    return list(map(float, resp.split(' ')))


def get_object_mask_color(client, obj_name):
    """Returns the (r, g, b) color UnrealCV paints this object with in object_mask mode."""
    resp = client.request(f'vget /object/{obj_name}/color')
    nums = list(map(int, re.findall(r'\d+', resp)))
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

    # Cache each object's mask color once up front
    mask_colors = {obj: get_object_mask_color(client, obj) for obj in TARGET_OBJECTS}

    for obj in TARGET_OBJECTS:
        mx, my, mz = get_object_location(client, obj)
        pitch = -math.degrees(math.atan2(HEIGHT, RADIUS))  # tilt down onto the object

        for yaw in YAWS:
            rad = math.radians(yaw)
            cx = mx + RADIUS * math.cos(rad)
            cy = my + RADIUS * math.sin(rad)
            cz = mz + HEIGHT

            client.request(f'vset /camera/{CAMERA}/location {cx:.2f} {cy:.2f} {cz:.2f}')
            client.request(f'vset /camera/{CAMERA}/rotation {pitch:.2f} {yaw + 180} 0')

            image_id += 1
            img_name = f'{obj}_{yaw:03d}.png'
            mask_name = f'{obj}_{yaw:03d}_mask.png'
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

            bbox = bbox_from_mask(mask_path, mask_colors[obj])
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