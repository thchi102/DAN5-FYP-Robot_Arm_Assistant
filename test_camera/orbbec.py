import cv2
import numpy as np
from pyorbbecsdk import *
import time

def frame_to_bgr_image(frame):
    width = frame.get_width()
    height = frame.get_height()
    color_format = frame.get_format()
    data = np.asanyarray(frame.get_data())
    image = np.zeros((height, width, 3), dtype=np.uint8)

    if color_format == OBFormat.RGB:
        image = np.resize(data, (height, width, 3))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif color_format == OBFormat.BGR:
        image = np.resize(data, (height, width, 3))
        # image is already BGR
    elif color_format == OBFormat.MJPG:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    else:
        print("Unsupported color format: {}".format(color_format))
        return None
    return image

def main():
    pipeline = Pipeline()
    config = Config()

    # Get all stream profiles
    try:
        profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        # Select a specific profile: 1920x1080 @ 30fps, MJPG or BGR
        # Usually MJPG is safer for USB bandwidth if available, or just take default.
        # Let's try to get a specific common one.
        try:
            color_profile = profile_list.get_video_stream_profile(1280, 720, OBFormat.MJPG, 30)
        except Exception as e:
            print(f"MJPG 720p profile not found or error ({e}), trying default RGB strategy...")
            try:
                color_profile = profile_list.get_video_stream_profile(1280, 720, OBFormat.RGB, 30)
            except Exception as e2:
                 print(f"RGB 720p also failed ({e2}). Using default profile.")
                 color_profile = profile_list.get_video_stream_profile(640, 480, OBFormat.RGB, 30)

        config.enable_stream(color_profile)
    except Exception as e:
        print(f"Error setting up profile: {e}")
        return

    try:
        pipeline.start(config)
    except Exception as e:
        print(f"Error starting pipeline: {e}")
        return

    print("Orbbec Camera started. Press 'q' or 'ESC' to exit.")

    while True:
        try:
            # Wait for up to 100ms for a frame
            frames = pipeline.wait_for_frames(100)
            if frames is None:
                continue

            color_frame = frames.get_color_frame()
            if color_frame is None:
                continue

            # Convert to OpenCV BGR image
            bgr_image = frame_to_bgr_image(color_frame)

            if bgr_image is not None:
                cv2.imshow("Orbbec Camera", bgr_image)

            key = cv2.waitKey(1)
            if key == ord('q') or key == 27:
                break
        except KeyboardInterrupt:
            break
        except OBError as e:
            print(f"Error getting frame: {e}")

    pipeline.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


