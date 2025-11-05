# scripts/realsense_live_seg.py
import argparse, json, os, time
import numpy as np
import cv2
from ultralytics import YOLO

# Try to import RealSense; keep None on macs without native SDK
try:
    import pyrealsense2 as rs
except Exception:
    rs = None

def iter_realsense_frames(width=640, height=480, fps=30):
    """Yield BGR frames from RealSense color stream, or return None if unavailable."""
    if rs is None:
        return None
    try:
        ctx = rs.context()
        if len(ctx.devices) == 0:
            return None
        pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        pipeline.start(cfg)
    except Exception:
        return None

    def gen():
        try:
            while True:
                frames = pipeline.wait_for_frames()
                c = frames.get_color_frame()
                if not c:
                    continue
                frame = np.asanyarray(c.get_data())
                yield frame
        finally:
            pipeline.stop()
    return gen()

def iter_uvc_frames(cam_index=None, width=640, height=480):
    """Yield BGR frames from a UVC camera via OpenCV (AVFoundation). Scan indices if needed."""
    def open_cap(idx):
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap

    if cam_index is not None:
        cap = open_cap(cam_index)
        if cap is None:
            return None
        def gen():
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    yield frame
            finally:
                cap.release()
        return gen()

    # If no index given, scan a few slots to find a working camera (RealSense color often shows up as a separate device)
    for idx in range(0, 6):
        cap = open_cap(idx)
        if cap is not None:
            def gen(cap=cap):
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            continue
                        yield frame
                finally:
                    cap.release()
            return gen()
    return None

def draw_results(vis, r, names):
    # masks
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

    # boxes + labels
    if r.boxes is not None and len(r.boxes) > 0:
        boxes = r.boxes.xyxy.cpu().numpy().astype(int)
        clss  = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), cidx, p in zip(boxes, clss, confs):
            name = names.get(int(cidx), str(int(cidx)))
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.putText(vis, f"{name} {p:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def main():
    ap = argparse.ArgumentParser(description="RealSense (preferred) with UVC fallback live segmentation")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--names", default="config.json")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--camera", type=int, default=None, help="UVC index to force (fallback only)")
    args = ap.parse_args()

    model = YOLO(args.weights)

    # optional names remap from config.json → {"names_map": {"0": "stem", "1": "root"}}
    names = getattr(getattr(model, "model", None), "names", {})
    if os.path.exists(args.names):
        try:
            with open(args.names) as f:
                cfg = json.load(f)
            nm = cfg.get("names_map")
            if isinstance(nm, dict):
                names = {int(k): v for k, v in nm.items()}
        except Exception:
            pass

    # Try RealSense first
    rs_stream = iter_realsense_frames()
    if rs_stream is not None:
        print("[INFO] Using RealSense color stream")
        frame_iter = rs_stream
    else:
        # Fallback to UVC/OpenCV
        print("[WARN] RealSense not available. Falling back to UVC (OpenCV).")
        uvc_stream = iter_uvc_frames(cam_index=args.camera)
        if uvc_stream is None:
            print("[ERROR] No UVC camera found. Plug the RealSense or pass --camera INDEX.")
            return
        frame_iter = uvc_stream

    for frame in frame_iter:
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, verbose=False)[0]
        vis = frame.copy()
        draw_results(vis, r, names)
        cv2.imshow("Segmentation (RS or UVC fallback)", vis)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
