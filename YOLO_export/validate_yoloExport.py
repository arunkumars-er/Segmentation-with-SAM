import cv2
import numpy as np
from pathlib import Path

# =============== CONFIG ===============
image_path = "/home/arun-er/Downloads/updated_bolt_tightening_Annot/images/ef1f65f4-frame_0141.jpg"
label_path = "/home/arun-er/Downloads/updated_bolt_tightening_Annot/labels/ef1f65f4-frame_0141.txt"
output_path = "overlay_verification.jpg"
alpha = 0.5  # transparency of overlay
# ======================================

# Load image
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")
h, w = image.shape[:2]

# Read YOLO segmentation label
with open(label_path, "r") as f:
    lines = f.readlines()

# Overlay each polygon from the file
overlay = image.copy()
for line in lines:
    parts = line.strip().split()
    cls = int(parts[0])
    coords = np.array(parts[1:], dtype=float).reshape(-1, 2)
    pts = np.stack((coords[:, 0] * w, coords[:, 1] * h), axis=1).astype(np.int32).reshape((-1, 1, 2))

    # Random color for visualization
    color = tuple(np.random.randint(0, 255, size=3).tolist())

    # Draw filled polygon
    cv2.fillPoly(overlay, [pts], color)
    cv2.polylines(overlay, [pts], True, (255, 255, 255), 1)

# Blend overlay with original image
blended = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

# Save result
cv2.imwrite(output_path, blended)
print(f" Saved overlay visualization → {output_path}")
