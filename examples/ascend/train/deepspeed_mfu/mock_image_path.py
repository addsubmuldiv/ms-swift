"""Resolve the single external image path in the historical mock Arrow cache."""
import os
from datasets import load_from_disk

data = load_from_disk('/data/train')
paths = set()
for image_list in data['images']:
    for image in image_list or []:
        if isinstance(image, str):
            paths.add(image)
        elif isinstance(image, dict) and not image.get('bytes') and image.get('path'):
            paths.add(image['path'])
if len(paths) > 1 or any(not os.path.isabs(p) for p in paths):
    raise SystemExit('Mock image cache must reference one absolute image path or embed image bytes')
if paths:
    print(next(iter(paths)))
