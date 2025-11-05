# scripts/realsense_exposure.py
import pyrealsense2 as rs
import numpy as np
import cv2

# ---------- settings you can tweak ----------
WIDTH, HEIGHT, FPS = 640, 480, 30
USE_AUTO_EXPOSURE = False    # set True if you want camera to do it
MANUAL_EXPOSURE = 200        # in RealSense units (around 100–400 is reasonable)
MANUAL_GAIN = 40             # 0–128 typically
# --------------------------------------------

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)

# start pipeline and get active device
profile = pipeline.start(config)

# get the color sensor to set options on it
device = profile.get_device()
color_sensor = device.first_color_sensor()

# now set exposure stuff
if USE_AUTO_EXPOSURE:
    color_sensor.set_option(rs.option.enable_auto_exposure, 1)
else:
    # turn off auto
    color_sensor.set_option(rs.option.enable_auto_exposure, 0)
    # set manual values
    color_sensor.set_option(rs.option.exposure, MANUAL_EXPOSURE)
    color_sensor.set_option(rs.option.gain, MANUAL_GAIN)

# optional: turn off emitter if it’s lighting up your scene
for s in device.sensors:
    if s.supports(rs.option.emitter_enabled):
        s.set_option(rs.option.emitter_enabled, 0)

try:
    while True:
        frames = pipeline.wait_for_frames()
        c = frames.get_color_frame()
        if not c:
            continue
        frame = np.asanyarray(c.get_data())
        cv2.imshow("RealSense SDK color (manual exposure)", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
