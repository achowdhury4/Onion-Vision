import cv2

MAX_IDX = 10  # try 0..9

for i in range(MAX_IDX):
    cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print(f"[{i}] not opened")
        continue

    ok, frame = cap.read()
    if not ok or frame is None:
        print(f"[{i}] opened but no frame")
        cap.release()
        continue

    shape = frame.shape
    if len(shape) == 2:
        kind = "GRAYSCALE (probably RealSense IR)"
    elif len(shape) == 3 and shape[2] == 3:
        kind = "COLOR (this is what we want)"
    else:
        kind = f"UNKNOWN shape={shape}"

    print(f"[{i}] OPEN -> {kind}, size={shape}")
    cap.release()