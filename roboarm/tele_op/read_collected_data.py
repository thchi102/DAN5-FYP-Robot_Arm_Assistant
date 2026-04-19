from piper_sdk import *
import os

import cv2
import numpy as np

import time
import pickle

data_dir = "/home/ethenj/Real2Sim_System/tele_op/data/25-07-21-14"

MIN_DEPTH = 20  # 20mm
MAX_DEPTH = 10000  # 10000mm

if __name__ == "__main__":
    # Example usage of uuid
    datas = []
    with open(os.path.join(data_dir, "piper_data.pkl"), "rb") as f:
        while True:
            try:
                datas.extend(pickle.load(f))
            except EOFError:
                break
    print(f"Loaded {len(datas)} data entries from piper_data.pkl")
    while True:
        # print(f"Loaded data: {data}")
        # for item in data:
        for data in datas:
            for key, value in data.items():
                print(f"{key}: {value}")
                # time.sleep(0.1)
                if key == "image_dir" and value is not None:
                    color_image_path = os.path.join(data_dir, "images", value["color"])
                    depth_image_path = os.path.join(data_dir, "depths", value["depth"])
                    color_image = cv2.imread(color_image_path)
                    depth_data = cv2.imread(depth_image_path, cv2.IMREAD_UNCHANGED)
                    
                    # Process depth data
                    depth_data = depth_data.astype(np.float32)

                    depth_data = np.where((depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH), depth_data, 0)
                    depth_data = depth_data.astype(np.uint16)
                    depth_image = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX)
                    depth_image = cv2.applyColorMap(depth_image.astype(np.uint8), cv2.COLORMAP_JET)
                    depth_image = cv2.addWeighted(color_image, 0.5, depth_image, 0.5, 0)
                    
                    cv2.imshow("Depth Image", depth_image)
                    cv2.waitKey(5)
                    
            time.sleep(0.01)
