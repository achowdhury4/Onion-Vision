# scripts/predict.py
import argparse, json, os
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to .pt weights")
    ap.add_argument("--source", required=True, help="image, folder, or video path")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--iou", type=float, default=None)
    ap.add_argument("--save", action="store_true", help="save results to runs/…")
    ap.add_argument("--show", action="store_true", help="display results window")
    ap.add_argument("--names", default="config.json", help="optional names map file")
    args = ap.parse_args()

    model = YOLO(args.weights)

    # optional names remap
    if os.path.exists(args.names):
        try:
            with open(args.names) as f:
                cfg = json.load(f)
            nm = cfg.get("names_map")
            if isinstance(nm, dict):
                model.model.names = {int(k): v for k, v in nm.items()}
        except Exception:
            pass

    overrides = {}
    if args.imgsz is not None:
        overrides["imgsz"] = args.imgsz
    if args.conf is not None:
        overrides["conf"] = args.conf
    if args.iou is not None:
        overrides["iou"] = args.iou
    overrides["save"] = args.save
    overrides["show"] = args.show

    model.predict(source=args.source, **overrides)

if __name__ == "__main__":
    main()
