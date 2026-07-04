# Blenderproc Pipeline

Diese Pipeline erzeugt aus der Blender-Szene Trainingsdaten mit RGB-Bildern, COCO-Anmerkungen und optionalen GAN-Masken.

## Voraussetzungen

- Python 3.14
- BlenderProc mit den Paketen aus `requirements.txt`

## Virtuelle Umgebung einrichten

Im Ordner `blenderproc_pipeline`:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Falls `python3.14` bei dir nicht direkt verfügbar ist, verwende den Pfad zu deiner Python-3.14-Installation.

## Einstellungen anpassen

In `render_pipeline.py` kannst du die wichtigsten Parameter direkt oben im Skript ändern:

- `MAX_MINES_TO_RENDER`: wie viele Minen maximal verarbeitet werden
- `VIEWS_PER_MINE`: wie viele Kameraperspektiven pro Mine erzeugt werden
- `CAMERA_RADIUS_MIN` / `CAMERA_RADIUS_MAX`: Abstand der Kamera zur Mine
- `CAMERA_ELEVATION_MIN` / `CAMERA_ELEVATION_MAX`: Höhenbereich der Kamera
- `EXPORT_GAN_MASKS`: ob zusätzliche Masken für das GAN exportiert werden
- `GAN_MASK_OUTPUT_DIR`: Zielordner für diese Masken

## Pipeline starten

Die Pipeline wird mit dem folgenden Befehl gestartet:

```bash
blenderproc run render_pipeline.py
```

Wichtig: Starte den Befehl im Ordner `blenderproc_pipeline`, damit die relativen Pfade zur Blender-Datei und zum Output stimmen.

## Ergebnis

Nach dem Lauf findest du die erzeugten Daten im Ordner `output/`:

- gerenderte Bilder
- `coco_annotations.json` mit den COCO-Annotationen
- optional Masken in `output/gan_masks/`

Damit kannst du die Daten anschließend direkt für Training oder Evaluation weiterverwenden.