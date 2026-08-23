"""
Run this INSIDE Unreal Engine 5's Python console -- not with an external
python.exe. Re-run it any time you add, move, or delete mine actors.

How to run it in the editor:
    Window > Developer Tools > Output Log
    -> in the toolbar, click the "Execute Python Script" icon (folder icon)
    -> browse to this file
    (or paste the contents into the Cmd box with the dropdown set to Python)

What it does:
    Finds every actor in the level whose static mesh asset is MESH_NAME
    ("pfm-mine"), sorts them into a stable order, and writes a JSON file
    mapping friendly names ("landmine_1", "landmine_2", ...) to each
    actor's *actual* internal object name -- the one UnrealCV reports
    through `vget /objects`. This is the bridge between the readable name
    you want and the auto-generated "StaticMeshActor_UAID_..." name that
    World Partition assigns.
"""

import json
import unreal

MESH_NAME = 'pfm-mine'          # asset name of the mine's static mesh
FRIENDLY_PREFIX = 'landmine'
OUTPUT_PATH = r'M:\PyCharm_Projects\mine-detection\mine_name_map.json'

actor_subsystem = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
all_actors = actor_subsystem.get_all_level_actors()

mines = []
for actor in all_actors:
    mesh_comp = actor.get_component_by_class(unreal.StaticMeshComponent)
    if mesh_comp is None:
        continue
    static_mesh = mesh_comp.get_editor_property('static_mesh')
    if static_mesh is None:
        continue
    if static_mesh.get_name() != MESH_NAME:
        continue
    loc = actor.get_actor_location()
    mines.append((loc.x, loc.y, actor))

# Stable, repeatable numbering: west-to-east, then north-to-south.
# (Rounding avoids float-noise reshuffling the order between runs.)
mines.sort(key=lambda t: (round(t[0], 1), round(t[1], 1)))

name_map = {}
for i, (_, _, actor) in enumerate(mines, start=1):
    friendly = f'{FRIENDLY_PREFIX}_{i}'
    loc = actor.get_actor_location()
    name_map[friendly] = {
        'internal_name': actor.get_name(),        # what UnrealCV sees
        'label': actor.get_actor_label(),           # what the Outliner shows
        'location': [loc.x, loc.y, loc.z],
    }

with open(OUTPUT_PATH, 'w') as f:
    json.dump(name_map, f, indent=2)

print(f'Wrote {len(name_map)} mine entries to {OUTPUT_PATH}')
for k, v in name_map.items():
    print(f'  {k} -> {v["internal_name"]}  (label: {v["label"]})')
