import os
import json
from PIL import Image, ImageDraw

# Pfade definieren
script_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(script_dir, "output")
preview_dir = os.path.join(output_dir, "previews")
json_path = os.path.join(output_dir, "coco_annotations.json")

# Erstelle den Vorschau-Ordner, falls er noch nicht existiert
os.makedirs(preview_dir, exist_ok=True)

with open(json_path, "r") as f:
    coco_data = json.load(f)

print(f"Generiere Vorschau-Bilder in: {preview_dir}")

for img_entry in coco_data["images"]:
    img_path = os.path.join(output_dir, img_entry["file_name"])
    
    if not os.path.exists(img_path):
        print(f"Warnung: {img_path} nicht gefunden.")
        continue
        
    # Bild laden
    img = Image.open(img_path)
    draw = ImageDraw.Draw(img)
    
    # Alle Boxen für dieses spezifische Bild filtern
    bboxes = [ann["bbox"] for ann in coco_data["annotations"] if ann["image_id"] == img_entry["id"]]
    
    # Rote Boxen zeichnen
    for bbox in bboxes:
        # COCO-Format ist: [x_min, y_min, width, height]
        x, y, w, h = bbox
        draw.rectangle([x, y, x + w, y + h], outline="red", width=3)
    
    # Das fertige Bild im neuen Preview-Ordner speichern
    preview_path = os.path.join(preview_dir, os.path.basename(img_entry["file_name"]))
    img.save(preview_path)

print("Erfolgreich abgeschlossen! Du kannst die Bounding Boxes jetzt im Ordner 'output/previews/' ansehen.")