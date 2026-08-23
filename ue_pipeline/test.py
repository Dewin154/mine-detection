import unrealcv
import json

client = unrealcv.Client(('127.0.0.1', 9000))
client.connect()

all_objects = client.request('vget /objects').split()

# Check each StaticMeshActor for a label property
for obj in all_objects:
    if obj.startswith('StaticMeshActor_'):
        try:
            # Try to get the label property
            label = client.request(f'vget /object/{obj}/Label')
            print(f"{obj} -> Label: {label}")
            if 'landmine' in label.lower():
                print(f"  ^^^ This is your landmine!")
        except Exception as e:
            print(f"{obj} -> No Label property ({e})")

client.disconnect()