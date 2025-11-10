
# Label Studio + Advanced Segment Anything (AdvancedSAM) — Local Setup Guide

This guide explains how to set up **Label Studio** locally with the **Advanced Segment Anything Model (AdvancedSAM)** for intelligent, interactive segmentation — no Docker required.

It includes:

* Full installation instructions
* Environment configuration
* Model launch commands
* Your custom labeling interface XML

---

## 📦 Overview

This setup connects **Label Studio** (for annotation) with the **Label Studio ML Backend** running the **Advanced Segment Anything Model**.

It enables:

* Smart segmentation via Facebook’s **Segment Anything** model (SAM)
* Lightweight mode using **MobileSAM**
* Interactive combination of **rectangle**, **keypoint**, and **brush** tools

All running locally on CPU or GPU.

---

## Requirements

* Python 3.9+
* Git
* At least 4 GB RAM (8 GB recommended)
* GPU (optional, for faster inference)

---

## ⚙️ Step-by-Step Setup

### 1️⃣ Install Label Studio

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install label-studio
```

Run it:

```bash
label-studio start
```

Then open:
 **[http://localhost:8080](http://localhost:8080)**  
    *use the IP of label-studio running

---

### 2️⃣ Get Your Access Token

Inside Label Studio UI:

* Go to **Account & Settings → Access Token**
* Copy the **Access Token** — you’ll need it for the model backend

---

### 3️⃣ Clone the ML Backend Repository

```bash
git clone https://github.com/HumanSignal/label-studio-ml-backend
cd label-studio-ml-backend/label_studio_ml/examples/segment_anything_model
```

---

### 4️⃣ Install Python Dependencies

```bash
pip install -r requirements.txt
```

---

### 5️⃣ Download AdvancedSAM / MobileSAM Model Weights

You can download all model weights with:

```bash
./download_models.sh
```

This will fetch the required weights into the `models/` folder.
Confirm that you have:

* `models/mobile_sam.pt` → for lightweight MobileSAM
* (Optional) `models/sam_vit_h.pth` → for original high-accuracy SAM

---

### 6️⃣ Set Environment Variables

Now configure Label Studio + SAM integration:

```bash
# URL where Label Studio is running
export LABEL_STUDIO_HOST=http://127.0.0.1:8080

# Your personal access token (from Label Studio web UI)
export LABEL_STUDIO_ACCESS_TOKEN=<your_access_token>

# Choose model variant: MobileSAM or SAM
export SAM_CHOICE=MobileSAM

# Path to your model weights
export MOBILESAM_CHECKPOINT=models/mobile_sam.pt

# (macOS fix, if needed)
# export KMP_DUPLICATE_LIB_OK=True
```

---

### 7️⃣ Start the AdvancedSAM Backend

Run the backend WSGI server manually:

```bash
python label_studio_ml/examples/segment_anything_model/_wsgi.py
```

You’ll see something like:

```
 * Serving Flask app 'segment_anything_model'
 * Running on http://0.0.0.0:9090 (Press CTRL+C to quit)
```

This means your **AdvancedSAM backend** is running locally on port **9090**.

---

### 8️⃣ Connect the Model to Label Studio

In Label Studio:

1. Go to your project.
2. Open **Settings → Model → Connect Model**.
3. Fill in:

   * **Title:** Advanced SAM (Local)
   * **URL:** `http://127.0.0.1:9090`
4. Click **Validate and Save** ✅

You’re now connected!

---

##  Labeling Interface Configuration (XML)

Paste this into **Label Studio → Labeling Interface → Code View**:

```xml
<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true" />

  <BrushLabels name="tag" toName="image">
    <Label value="worker" background="#E6194B" />
    <Label value="torque_wrench" background="#F58231" />
    <Label value="marker" background="#FFE119" />
    <Label value="motor_winding" background="#3CB44B" />
    <Label value="bolt1" background="#4363D8" />
    <Label value="bolt2" background="#911EB4" />
    <Label value="bolt3" background="#F032E6" />
    <Label value="bolt4" background="#808080" />
  </BrushLabels>

  <KeyPointLabels name="tag2" toName="image" smart="true">
    <Label value="worker" background="#E6194B" smart="true" showInline="true" />
    <Label value="torque_wrench" background="#F58231" smart="true" showInline="true" />
    <Label value="marker" background="#FFE119" smart="true" showInline="true" />
    <Label value="motor_winding" background="#3CB44B" smart="true" showInline="true" />
    <Label value="bolt1" background="#4363D8" smart="true" showInline="true" />
    <Label value="bolt2" background="#911EB4" smart="true" showInline="true" />
    <Label value="bolt3" background="#F032E6" smart="true" showInline="true" />
    <Label value="bolt4" background="#808080" smart="true" showInline="true" />
  </KeyPointLabels>

  <RectangleLabels name="tag3" toName="image" smart="true">
    <Label value="worker" background="#E6194B" smart="true" showInline="true" />
    <Label value="torque_wrench" background="#F58231" smart="true" showInline="true" />
    <Label value="marker" background="#FFE119" smart="true" showInline="true" />
    <Label value="motor_winding" background="#3CB44B" smart="true" showInline="true" />
    <Label value="bolt1" background="#4363D8" smart="true" showInline="true" />
    <Label value="bolt2" background="#911EB4" smart="true" showInline="true" />
    <Label value="bolt3" background="#F032E6" smart="true" showInline="true" />
    <Label value="bolt4" background="#808080" smart="true" showInline="true" />
  </RectangleLabels>

  <Relations>
    <Relation value="connected_to" />
    <Relation value="attached_to" />
  </Relations>
</View>
```

check the interactive annotation tools
---

## How to Annotate with AdvancedSAM

1. Upload your images to the project.
2. Use the **rectangle** or **keypoint** tool (purple “smart” icons) to create SAM prompts.
3. Hold **`Alt`** when clicking keypoints for **negative prompts** (areas to exclude).
4. Once satisfied, click the **checkmark outside** the image to finalize the mask.
5. You can refine manually with the **brush tool**.

---

## 💾 Exporting Annotations

Since AdvancedSAM uses brush-style labels, use the following export types:

* **NumPy masks (.npy)**
* **PNG masks (.png)**
> direct COCO or YOLO exports are not supported for brush-based annotations.

* **use brush to COCO export**
    > use the YOLO_export to export to YOLO from COCO json

## Example Quick Start Commands

```bash
# Start Label Studio
label-studio start

# In a separate terminal
cd label-studio-ml-backend/label_studio_ml/examples/segment_anything_model

export LABEL_STUDIO_HOST=http://127.0.0.1:8080
export LABEL_STUDIO_ACCESS_TOKEN=<your_access_token>
export SAM_CHOICE=MobileSAM
export MOBILESAM_CHECKPOINT=models/mobile_sam.pt

python _wsgi.py
```

---

## ⚡ Tips

* Use **MobileSAM** for CPU or lightweight GPU inference (~1s/image)
* Use **SAM** for high-accuracy masks (requires strong GPU)
* For mixed-size image datasets, use AdvancedSAM instead of ONNX
* Disable “Auto accept annotation suggestions” in Label Studio for better control

---

## References

* [Label Studio Documentation](https://labelstud.io/guide/)
* [Label Studio ML Backend](https://github.com/HumanSignal/label-studio-ml-backend)
* [Segment Anything Paper (Meta, 2023)](https://arxiv.org/abs/2304.02643)
* [MobileSAM Paper (2023)](https://arxiv.org/abs/2306.14289)

---
