import blenderproc as bproc
import numpy as np
import bpy
from mathutils import Vector
from PIL import Image

# 1. BlenderProc initialisieren
bproc.init()

# Blenderproc auf GPU setzen, falls verfügbar (CUDA)
bproc.renderer.set_render_devices(use_only_cpu=False, desired_gpu_device_type=["OPTIX", "CUDA"])

# 2. Die vorbereitete Szene laden
import os
blend_path = os.path.join(os.path.dirname(__file__), "..", "blenderproc_pipeline", "mines.blend")
objs = bproc.loader.load_blend(blend_path)

# --- FIX: Beleuchtung (Sonne) hinzufügen, da BlenderProc World-Settings oft ignoriert ---
light = bproc.types.Light()
light.set_type("SUN")
light.set_energy(3.0)  # Helligkeit der Sonne (erhöhen falls immer noch zu dunkel)
light.set_color([1.0, 0.95, 0.9])  # Leicht warmes Licht
light.set_rotation_euler([0.78, 0.5, 0]) # Schräg von oben

# 3. Die Minen finden (hier über den regex, achte auf exakte Starts mit "Mine" oder "mine")
minen = bproc.filter.by_attr(objs, "name", "^[Mm]ine.*", regex=True)
print(f"DEBUG: Es wurden {len(minen)} Minen für das Labelling gefunden!")

# 4. Kategorie-ID für die Minen setzen (Wichtig für die Trainingsdaten)
# Alles, was ID 1 hat, wird später als Bounding Box erkannt. Der Rest (Gras) wird ignoriert.
for mine in minen:
    mine.set_cp("category_id", 1)

# Konfiguration: für Tests nur einen Teil der Minen rendern und pro Mine nur wenige Blickwinkel erzeugen.
MAX_MINES_TO_RENDER = 500  # z.B. 3 für Schnelltests
VIEWS_PER_MINE = 30
CAMERA_RADIUS_MIN = 0.1
CAMERA_RADIUS_MAX = 1.0
CAMERA_ELEVATION_MIN = 15
CAMERA_ELEVATION_MAX = 50
EXPORT_GAN_MASKS = True
GAN_MASK_OUTPUT_DIR = "output/gan_masks"

selected_mines = minen if MAX_MINES_TO_RENDER is None else minen[:MAX_MINES_TO_RENDER]
print(f"DEBUG: Rendering für {len(selected_mines)} von {len(minen)} Minen")


def get_world_location(obj):
    if hasattr(obj, "get_bound_box"):
        try:
            bb = obj.get_bound_box()
            center = np.mean(bb, axis=0)
            if np.linalg.norm(center) > 1e-6:
                return np.array(center)
        except Exception:
            pass

    if hasattr(obj, "blender_obj") and obj.blender_obj is not None:
        blender_obj = obj.blender_obj
        try:
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = blender_obj.evaluated_get(depsgraph)
            if len(evaluated.bound_box) == 8:
                bb_world = np.array([evaluated.matrix_world @ Vector(corner) for corner in evaluated.bound_box])
                center = np.mean(bb_world, axis=0)
                if np.linalg.norm(center) > 1e-6:
                    return np.array(center)
        except Exception:
            pass

        return np.array(blender_obj.matrix_world.to_translation())

    if hasattr(obj, "get_local2world_mat"):
        return np.array(obj.get_local2world_mat()[:3, 3])
    return np.array(obj.get_location())

# 5. Kamera-Positionen pro Mine generieren
for mine in selected_mines:
    mine_location = get_world_location(mine)
    mine_origin = np.array(mine.get_origin()) if hasattr(mine, "get_origin") else mine_location
    print(f"DEBUG: Kamera-Views für Mine {mine.get_name()} bei bbox={mine_location.tolist()} origin={mine_origin.tolist()}")

    for _ in range(VIEWS_PER_MINE):
        # Samples werden in einer "Schale" um die jeweilige Mine gezogen.
        location = bproc.sampler.shell(
            center=mine_location,
            radius_min=CAMERA_RADIUS_MIN,
            radius_max=CAMERA_RADIUS_MAX,
            elevation_min=CAMERA_ELEVATION_MIN,
            elevation_max=CAMERA_ELEVATION_MAX,
        )

        # Blickrichtung berechnen: Kamera schaut auf die aktuelle Mine.
        forward_vec = mine_location - location
        cam2world_matrix = bproc.math.build_transformation_mat(
            location,
            bproc.camera.rotation_from_forward_vec(forward_vec)
        )

        # Pose zur Pipeline hinzufügen
        bproc.camera.add_camera_pose(cam2world_matrix)

# 6. Rendern starten
# BlenderProc rendert RGB-Bilder und gleichzeitig die Masken für die Bounding Boxes
bproc.renderer.set_max_amount_of_samples(50) # Samples anpassen je nach gewünschter Qualität

data = bproc.renderer.render()

# --- MODAL BOUNDING BOX FIX (Verdeckung durch Gras aktivieren) ---
# Anstatt das Gras auszublenden, sorgen wir dafür, dass es weiterhin die Mine verdeckt,
# aber in der SegMap KEINE falschen IDs (Schatten) mehr werfen kann.
# Wir machen nach dem RGB-Render alle Original-Materialien komplett schwarz (ID 0), 
# erhalten dabei aber ihre Alpha-Masken für die exakten Grashalm-Umrisse!
for mat in bpy.data.materials:
    if mat.use_nodes:
        for node in mat.node_tree.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                if 'Base Color' in node.inputs:
                    node.inputs['Base Color'].default_value = (0, 0, 0, 1)
                if 'Specular IOR Level' in node.inputs:
                    node.inputs['Specular IOR Level'].default_value = 0.0
                elif 'Specular' in node.inputs:
                    node.inputs['Specular'].default_value = 0.0
                if 'Emission Color' in node.inputs:
                    node.inputs['Emission Color'].default_value = (0, 0, 0, 1)
            elif node.type == 'EMISSION':
                if 'Color' in node.inputs:
                    node.inputs['Color'].default_value = (0, 0, 0, 1)

# SegMap ungestört rendern: Gras ist jetzt perfekt als ID 0 (Hintergrund) kodiert, 
# blockiert aber physisch die Mine. Komplett verdeckte Minen werfen somit keine Box mehr!
seg_data = bproc.renderer.render_segmap(map_by=["class", "instance", "name"])

if EXPORT_GAN_MASKS:
    os.makedirs(GAN_MASK_OUTPUT_DIR, exist_ok=True)
    for frame_idx, class_segmap in enumerate(seg_data["class_segmaps"]):
        gan_mask = (class_segmap > 0).astype(np.uint8) * 255
        Image.fromarray(gan_mask, mode="L").save(
            os.path.join(GAN_MASK_OUTPUT_DIR, f"mask_{frame_idx:04d}.png")
        )

# 7. Daten im COCO Format exportieren
# Erstellt einen Ordner "output", in dem die Bilder und die annotations.json landen
bproc.writer.write_coco_annotations(
    "output/",
    instance_segmaps=seg_data["instance_segmaps"],
    instance_attribute_maps=seg_data["instance_attribute_maps"],
    colors=data["colors"],
    color_file_format="JPEG"
)
