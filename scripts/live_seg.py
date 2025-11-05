# scripts/live_seg.py
import argparse, json, os
import cv2, numpy as np
from ultralytics import YOLO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to .pt weights")
    ap.add_argument("--names", default="config.json", help="optional JSON with names_map")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.15)

    ap.add_argument("--iou", type=float, default=0.5)
    # accept both --cam (old) and --camera (what your Makefile uses)
    ap.add_argument("--cam", "--camera", dest="cam", type=int, default=0)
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

    # open webcam, try regular first, then AVFoundation (mac)
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.cam, cv2.CAP_AVFOUNDATION)
    assert cap.isOpened(), "Camera failed to open"

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        r = model.predict(
            frame,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            verbose=False
        )[0]

        vis = frame.copy()

        # draw masks
        if r.masks is not None:
            masks = r.masks.data.cpu().numpy()
            H, W = vis.shape[:2]
            for mask in masks:
                msk = (mask > 0.5).astype(np.uint8)
                msk = cv2.resize(msk, (W, H), interpolation=cv2.INTER_NEAREST)
                color = (200, 200, 200)
                cnts, _ = cv2.findContours(msk * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, color, 2)
                idx = msk.astype(bool)
                vis[idx] = (0.6 * vis[idx] + 0.4 * np.array(color)).astype(np.uint8)

        # draw boxes + labels
        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy().astype(int)
            clss = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, p in zip(boxes, clss, confs):
                name = model.model.names[c] if hasattr(model, "model") and hasattr(model.model, "names") else str(c)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(vis, f"{name} {p:.2f}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("YOLOv8-seg (webcam)", vis)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
