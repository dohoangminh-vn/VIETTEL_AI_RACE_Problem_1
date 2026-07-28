import os
import struct
import numpy as np

# COLMAP camera model ID to name mapping
CAMERA_MODEL_IDS = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    7: "FOV",
    8: "THIN_PRISM_RADIAL"
}

def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    data = fid.read(num_bytes)
    return struct.unpack(f"{endian_character}{format_char_sequence}", data)

def read_cameras_bin(path):
    cameras = {}
    if not os.path.exists(path):
        return cameras
    with open(path, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(fid, 24, "iiQQ")
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            model_name = CAMERA_MODEL_IDS.get(model_id, f"UNKNOWN (ID: {model_id})")
            width = camera_properties[2]
            height = camera_properties[3]
            
            # Determine number of parameters depending on model
            if model_id == 0:    # SIMPLE_PINHOLE (f, cx, cy)
                num_params = 3
            elif model_id == 1:  # PINHOLE (fx, fy, cx, cy)
                num_params = 4
            elif model_id == 2:  # SIMPLE_RADIAL (f, cx, cy, k)
                num_params = 4
            elif model_id == 3:  # RADIAL (f, cx, cy, k1, k2)
                num_params = 5
            elif model_id in [4, 5]: # OPENCV, OPENCV_FISHEYE (fx, fy, cx, cy, k1, k2, p1, p2)
                num_params = 8
            else:
                num_params = 0  # Fallback
                
            if num_params > 0:
                params = read_next_bytes(fid, num_params * 8, "d" * num_params)
            else:
                params = ()
                
            cameras[camera_id] = {
                "id": camera_id,
                "model": model_name,
                "width": width,
                "height": height,
                "params": params
            }
    return cameras

def read_images_bin(path, max_images=3):
    images = {}
    if not os.path.exists(path):
        return images
    with open(path, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        count = 0
        for _ in range(num_reg_images):
            binary_image_header_properties = read_next_bytes(fid, 64, "idddddddi")
            image_id = binary_image_header_properties[0]
            qvec = np.array(binary_image_header_properties[1:5]) # qw, qx, qy, qz
            tvec = np.array(binary_image_header_properties[5:8]) # tx, ty, tz
            camera_id = binary_image_header_properties[8]
            
            image_name = ""
            while True:
                char = fid.read(1).decode("utf-8")
                if char == "\0":
                    break
                image_name += char
            
            num_points2D = read_next_bytes(fid, 8, "Q")[0]
            fid.seek(num_points2D * 24, 1) # Skip 2D points to reach next header
            
            if count < max_images:
                images[image_name] = {
                    "id": image_id,
                    "qvec": qvec,
                    "tvec": tvec,
                    "camera_id": camera_id
                }
                count += 1
            if count >= max_images and len(images) >= max_images:
                break
    return images

# Test reading for bonsai (PINHOLE/SIMPLE_PINHOLE) and HCM0421 (SIMPLE_RADIAL)
print("=== PARSING CAMERAS & IMAGES FOR SCENE: bonsai ===")
bonsai_cameras = read_cameras_bin("bonsai/train/sparse/0/cameras.bin")
for cid, cam in bonsai_cameras.items():
    print(f"Camera ID: {cid}")
    print(f"  Model: {cam['model']}")
    print(f"  Resolution: {cam['width']}x{cam['height']}")
    print(f"  Params (f/fx, fy/cx, cy/k...): {cam['params']}")

bonsai_images = read_images_bin("bonsai/train/sparse/0/images.bin", max_images=2)
for name, img in bonsai_images.items():
    print(f"Image: {name}")
    print(f"  Rotation Qvec (qw, qx, qy, qz): {img['qvec']}")
    print(f"  Translation Tvec (tx, ty, tz): {img['tvec']}")
    print(f"  Using Camera ID: {img['camera_id']}")

print("\n=== PARSING CAMERAS & IMAGES FOR SCENE: HCM0421 ===")
hcm_cameras = read_cameras_bin("HCM0421/train/sparse/0/cameras.bin")
for cid, cam in hcm_cameras.items():
    print(f"Camera ID: {cid}")
    print(f"  Model: {cam['model']}")
    print(f"  Resolution: {cam['width']}x{cam['height']}")
    print(f"  Params: {cam['params']}")

hcm_images = read_images_bin("HCM0421/train/sparse/0/images.bin", max_images=2)
for name, img in hcm_images.items():
    print(f"Image: {name}")
    print(f"  Rotation Qvec: {img['qvec']}")
    print(f"  Translation Tvec: {img['tvec']}")
    print(f"  Using Camera ID: {img['camera_id']}")
