PY := python3
VENV := .venv
ACT := . $(VENV)/bin/activate;

.PHONY: venv install train predict live realsense clean
venv:
	$(PY) -m venv $(VENV)

install: venv
	$(ACT) pip install -U pip
	$(ACT) pip install -r requirements.txt
train:
	$(ACT) $(PY) scripts/train.py --data data/data.yaml --model models/best.pt --epochs 100 --imgsz 640 --name train_v11_seg

predict:
	$(ACT) $(PY) scripts/predict.py --weights models/best.pt --source data/images/val --save
live:
	$(ACT) $(PY) scripts/live_seg.py --weights models/best.pt --camera 0

realsense:
	$(ACT) $(PY) scripts/realsense_live_seg.py --weights models/best.pt
clean:
	rm -rf runs __pycache__ */__pycache__