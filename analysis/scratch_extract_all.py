import h5py
import numpy as np
from PIL import Image

f = h5py.File("IsaacLab/datasets/visual_test.hdf5", "r")
demo = f["data/demo_0"]

for cam in ["top_rgb", "front_rgb", "wrist_rgb"]:
    try:
        img = demo[f"obs/{cam}"][0]
        if img.shape[-1] == 4:
            im = Image.fromarray(img, mode="RGBA").convert("RGB")
        else:
            im = Image.fromarray(img, mode="RGB")
        im.save(f"/isaac-sim/.gemini/antigravity/brain/540808db-246a-4bc4-8dc5-23371418e3aa/{cam}_frame0.jpg")
        print(f"Saved {cam}_frame0.jpg")
    except Exception as e:
        print(f"Failed to process {cam}: {e}")
