# COCO to YOLO Converter

This script converts **COCO-format annotations** (from Label Studio or other tools) into **YOLO-compatible format** for training object detection or segmentation models. It simplifies data preparation by automatically converting bounding boxes, segmentation masks, and keypoints while organizing files neatly into YOLO-style folders.

basically labelstudio+sam uses Run-Length Encoding(RLE) format to store this segmented value, there is no direct convertion to yolo format and its **not possible**, so we do export **brush to COCO** format. then we use this script to convert COCO to yolo format. It basically uses the boudnig box values in output.json.


---

## How It Works

1. The script reads all `.json` files from the specified COCO annotation directory.  
2. It extracts class information and saves it as `classes.txt`.  
3. For each image entry, it converts COCO-style bounding boxes `(x, y, w, h)` to YOLO format `(x_center, y_center, width, height)` normalized to image size.  
4. If segmentation data is available, **polygon coordinates are also converted and normalized**.  
5. The corresponding images are copied from the source directory into a new folder structure inside your chosen output directory.  
6. The converted YOLO label files are stored in the `labels/` folder with the same filenames as the images.

---

## How to Use

1. Install dependencies:
   ```bash
   pip install opencv-python tqdm pycocotools numpy

2. modify the final convert_coco_json() call:
    \*
    convert_coco_json(
    json_dir="/path/to/coco_json_folder",
    output_dir="/path/to/output_folder",
    real_images_dir="/path/to/source_images",
    use_segments=True,
    use_keypoints=False,
    cls91to80=False)
    *\
3. output directory will contain:
    ```
    output_dir/
    ├── images/      # All copied source images
    ├── labels/      # YOLO-format label files (.txt)
    └── classes.txt  # Class names list

## How to Verify

After converting COCO to YOLO format, it’s important to confirm that the conversion worked correctly.  
You can verify the results in two ways — by checking the files and by visually inspecting overlays.

### 1. Check Labels and Classes
- Open a few `.txt` files inside the `labels/` directory.  
  Each line should start with a **class ID** followed by normalized coordinates (values between 0 and 1).  
- Make sure the number of `.txt` files matches the number of images in the `images/` folder.  
- Open `classes.txt` and verify that all expected class names are listed.

### 2. Visual Verification (Recommended)
Use the included `validate_yoloExport.py` script to visualize segmentation or bounding boxes on top of the image:
    ```bash
    python validate_yoloExport.py

- change the corresponding file used image and label in place of `image_path` and `label_path` in `validate_yoloExport.py`
- This will create a file like: `overlay_verification.jpg`  wihch is `output_path`
- It shows the segmentation masks or polygons blended with the original image.
- If the shapes align correctly with the object boundaries, your conversion is successful.
## References

* [Ultralytics JSON2YOLO ](https://github.com/ultralytics/JSON2YOLO)
* [Ultralytics converter](https://github.com/hujiecpp/PE3R/blob/6f988ebd3e2bc8192843be42eb59c99acd2852f2/modules/ultralytics/yolo/data/converter.py#L118)
