
# Onion Vision Project

Setup for training and running a YOLOv8 segmentation model (stems/roots) with webcam or Intel RealSense.


```bash
# 1) create and activate venv (Mac)
python3 -m venv .venv && source .venv/bin/activate

# 2) install dependencies
pip install -r requirements.txt

# 3) add your images + labels under data/images/* and data/labels/*
#    keep matching filenames between images and labels (YOLOv8-seg format)

# 4) edit data/data.yaml if needed (class names, paths)

# 5) train
python scripts/train.py --name train1

# 6) predict on a folder of images
python scripts/predict.py --weights runs/segment/train1/weights/best.pt --source data/images/val

# 7) live webcam
python scripts/live_seg.py --weights runs/segment/train1/weights/best.pt

# 8) RealSense (color stream)
python scripts/realsense_live_seg.py --weights runs/segment/train1/weights/best.pt
```
