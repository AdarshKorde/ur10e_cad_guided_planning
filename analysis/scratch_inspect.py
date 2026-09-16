import h5py
import numpy as np

f = h5py.File("IsaacLab/datasets/visual_test.hdf5", "r")
demo = f["data/demo_0"]
top_rgb = demo["obs/top_rgb"]

print(f"Shape: {top_rgb.shape}")
print(f"Dtype: {top_rgb.dtype}")
print(f"Min: {np.min(top_rgb[0])}, Max: {np.max(top_rgb[0])}")

img = top_rgb[0]

from PIL import Image
if img.shape[-1] == 4:
    im = Image.fromarray(img, mode="RGBA").convert("RGB")
else:
    im = Image.fromarray(img, mode="RGB")
im.save("/isaac-sim/.gemini/antigravity/brain/540808db-246a-4bc4-8dc5-23371418e3aa/top_rgb_frame0.jpg")
print("Image saved successfully.")
