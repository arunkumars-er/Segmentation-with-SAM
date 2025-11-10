# ------------------ COCO TO YOLO CONVERSION ------------------
import json
import os
import cv2
import numpy as np
import shutil
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict
from pycocotools import mask
from utils import *



def convert_coco_json(json_dir, output_dir, real_images_dir, use_segments=False, use_keypoints=False, cls91to80=False):
    """
    Convert COCO-format JSON exported from Label Studio to YOLO segmentation format.
    - Writes labels into: <output_dir>/labels/result_coco/
    - Writes images into: <output_dir>/images/
    - Writes classes.txt into: <output_dir>/classes.txt
    """
    save_dir = Path(output_dir)
    labels_dir = save_dir / "labels" 
    images_dir = save_dir / "images"
    labels_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    coco80 = coco91_to_coco80_class()
    real_images_dir = Path(real_images_dir)
    missing_images = []

    # ---- Iterate over COCO JSON files ----
    for json_file in sorted(Path(json_dir).resolve().glob("*.json")):
        with open(json_file) as f:
            data = json.load(f)

        #  Write classes.txt in output_dir root
        if "categories" in data:
            category_names = [cat["name"] for cat in data["categories"]]
            classes_path = save_dir / "classes.txt"
            with open(classes_path, "w") as f2:
                for name in category_names:
                    f2.write(f"{name}\n")
            print(f" Saved {len(category_names)} classes to {classes_path}")

        # Build dictionaries
        images = {"%g" % x["id"]: x for x in data["images"]}
        imgToAnns = defaultdict(list)
        for ann in data["annotations"]:
            imgToAnns[ann["image_id"]].append(ann)

        # ---- Process each image ----
        for img_id, anns in tqdm(imgToAnns.items(), desc=f"Processing {json_file.name}"):
            img = images["%g" % img_id]
            h, w, f = img["height"], img["width"], img["file_name"]
            f = f.split("/")[-1]

            # Fix Label Studio random prefix (e.g. d52b7cde-frame_000253.jpg → frame_000253.jpg)
            clean_name = f.split("-")[-1] if "-" in f else f

            # Copy image from real local path
            src_img = real_images_dir / clean_name
            dst_img = images_dir / f
            if src_img.exists():
                if not dst_img.exists():
                    shutil.copy(src_img, dst_img)
            else:
                missing_images.append(f)

            # Collect YOLO annotations
            bboxes = []
            segments = []
            keypoints = []

            for ann in anns:
                if len(ann["bbox"]) == 0:
                    box = bbox_from_keypoints(ann)
                else:
                    box = np.array(ann["bbox"], dtype=np.float64)
                box[:2] += box[2:] / 2  # xy top-left → center
                box[[0, 2]] /= w
                box[[1, 3]] /= h
                if box[2] <= 0 or box[3] <= 0:
                    continue

                cls = coco80[ann["category_id"] - 1] if cls91to80 else ann["category_id"] - 1
                box = [cls] + box.tolist()
                if box not in bboxes:
                    bboxes.append(box)

                if use_segments:
                    if len(ann["segmentation"]) == 0:
                        segments.append([])
                        continue
                    if isinstance(ann["segmentation"], dict):
                        ann["segmentation"] = rle2polygon(ann["segmentation"])
                    if len(ann["segmentation"]) > 1:
                        s = merge_multi_segment(ann["segmentation"])
                        s = (np.concatenate(s, axis=0) / np.array([w, h])).reshape(-1).tolist()
                    else:
                        s = [j for i in ann["segmentation"] for j in i]
                        s = (np.array(s).reshape(-1, 2) / np.array([w, h])).reshape(-1).tolist()
                    s = [cls] + s
                    if s not in segments:
                        segments.append(s)

                if use_keypoints:
                    if "keypoints" not in ann:
                        keypoints.append([])
                        continue
                    else:
                        k = (
                            np.array(ann["keypoints"]).reshape(-1, 3)
                            / np.array([w, h, 1])
                        ).reshape(-1).tolist()
                        k = box + k
                        keypoints.append(k)

            # Write YOLO label file (same filename, inside labels/result_coco/)
            label_path = (labels_dir / f).with_suffix(".txt")
            with open(label_path, "w") as file:
                for i in range(len(bboxes)):
                    if use_keypoints:
                        line = *(keypoints[i]),
                    else:
                        line = *(segments[i] if use_segments and len(segments[i]) > 0 else bboxes[i]),
                    file.write(("%g " * len(line)).rstrip() % line + "\n")

    # ---- Missing image summary ----
    if missing_images:
        print(f"\n Warning: {len(missing_images)} images referenced but not found locally:")
        for m in missing_images:
            print(f"  - {m}")
    else:
        print("\n✅ All referenced images found and copied successfully!")

    print(f" Labels saved in: {labels_dir}")
    print(f" Images saved in: {images_dir}")


# ------------------ Helper Functions ------------------

def bbox_from_keypoints(ann):
    if "keypoints" not in ann:
        return
    k = np.array(ann["keypoints"]).reshape(-1, 3)
    x_list, y_list, v_list = zip(*k)
    box = [min(x_list), min(y_list), max(x_list) - min(x_list), max(y_list) - min(y_list)]
    return np.array(box, dtype=np.float64)


def show_kpt_shape_flip_idx(data):
    for category in data["categories"]:
        if "keypoints" not in category:
            continue
        keypoints = category["keypoints"]
        num = len(keypoints)
        print("kpt_shape: [" + str(num) + ", 3]")
        flip_idx = list(range(num))
        for i, name in enumerate(keypoints):
            name = name.lower()
            left_pos = name.find("left")
            if left_pos < 0:
                continue
            name_right = name.replace("left", "right")
            for j, namej in enumerate(keypoints):
                namej = namej.lower()
                if namej == name_right:
                    flip_idx[i] = j
                    flip_idx[j] = i
                    break
        print("flip_idx: [" + ", ".join(str(x) for x in flip_idx) + "]")



# ------------------ Helper Functions ------------------

def bbox_from_keypoints(ann):
    if 'keypoints' not in ann:
        return
    k = np.array(ann['keypoints']).reshape(-1, 3)
    x_list, y_list, v_list = zip(*k)
    box = [min(x_list), min(y_list), max(x_list) - min(x_list), max(y_list) - min(y_list)]
    return np.array(box, dtype=np.float64)


def show_kpt_shape_flip_idx(data):
    for category in data['categories']:
        if 'keypoints' not in category:
            continue
        keypoints = category['keypoints']
        num = len(keypoints)
        print('kpt_shape: [' + str(num) + ', 3]')
        flip_idx = list(range(num))
        for i, name in enumerate(keypoints):
            name = name.lower()
            left_pos = name.find('left')
            if left_pos < 0:
                continue
            name_right = name.replace('left', 'right')
            for j, namej in enumerate(keypoints):
                namej = namej.lower()
                if namej == name_right:
                    flip_idx[i] = j
                    flip_idx[j] = i
                    break
        print('flip_idx: [' + ', '.join(str(x) for x in flip_idx) + ']')


def delete_dsstore(path='../datasets'):
    from pathlib import Path
    files = list(Path(path).rglob('.DS_store'))
    print(files)
    for f in files:
        f.unlink()


# ------------------ Run ------------------

if __name__ == '__main__':
    # convert_coco_json(
    #     json_dir='/home/arun-er/Downloads/project-5-at-2025-11-06-10-44-ce68ebce',  # your exported COCO JSON folder
    #     use_segments=True,    # keep True for brush/mask annotations
    #     use_keypoints=False,
    #     cls91to80=False
    # )

# ------------------ Run ------------------



    convert_coco_json(
        json_dir="/home/arun-er/Downloads/project-5-at-2025-11-06-10-44-ce68ebce",   # your exported COCO JSON folder
        output_dir="/home/arun-er/Documents/tecumseh_bolt_tightening/new_dir",   # output directory
        real_images_dir="/home/arun-er/Documents/tecumseh_bolt_tightening/data/11",  # your actual local images
        use_segments=True,    # important for brush/mask labels
        use_keypoints=False,
        cls91to80=False
    )
