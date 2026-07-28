import os
import struct
import cv2
import numpy as np

# COLMAP camera model mapping
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8)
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
            width = camera_properties[2]
            height = camera_properties[3]
            
            model_name, num_params = CAMERA_MODELS.get(model_id, ("UNKNOWN", 0))
            if num_params > 0:
                params = read_next_bytes(fid, num_params * 8, "d" * num_params)
            else:
                params = ()
                
            cameras[camera_id] = {
                "id": camera_id,
                "model_id": model_id,
                "model_name": model_name,
                "width": width,
                "height": height,
                "params": list(params)
            }
    return cameras

def write_cameras_bin(cameras, path):
    with open(path, "wb") as fid:
        fid.write(struct.pack("<Q", len(cameras)))
        for camera_id, cam in cameras.items():
            fid.write(struct.pack("<iiQQ", cam["id"], cam["model_id"], cam["width"], cam["height"]))
            fid.write(struct.pack("<" + "d" * len(cam["params"]), *cam["params"]))

def undistort_scene(scene_dir):
    sparse_dir = os.path.join(scene_dir, "train", "sparse", "0")
    cameras_bin_path = os.path.join(sparse_dir, "cameras.bin")
    images_dir = os.path.join(scene_dir, "train", "images")
    
    if not os.path.exists(cameras_bin_path) or not os.path.exists(images_dir):
        print(f"Skipping {scene_dir}: sparse/0/cameras.bin or train/images missing.")
        return False

    cameras = read_cameras_bin(cameras_bin_path)
    need_undistort = False
    
    for cid, cam in cameras.items():
        if cam["model_name"] in ["SIMPLE_RADIAL", "RADIAL", "OPENCV", "OPENCV_FISHEYE"]:
            need_undistort = True
            break
            
    if not need_undistort:
        print(f"Scene {scene_dir} is already PINHOLE / undistorted.")
        return True

    print(f"Undistorting scene: {scene_dir}...")
    updated_cameras = {}
    
    for cid, cam in cameras.items():
        W, H = cam["width"], cam["height"]
        model = cam["model_name"]
        params = cam["params"]
        
        if model == "SIMPLE_RADIAL":
            f, cx, cy, k = params
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
            D = np.array([k, 0, 0, 0], dtype=np.float64)
        elif model == "RADIAL":
            f, cx, cy, k1, k2 = params
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
            D = np.array([k1, k2, 0, 0], dtype=np.float64)
        elif model == "OPENCV":
            fx, fy, cx, cy, k1, k2, p1, p2 = params
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
            D = np.array([k1, k2, p1, p2], dtype=np.float64)
        else:
            # Pinhole already
            updated_cameras[cid] = cam
            continue

        # Compute new camera matrix without black borders (alpha=0)
        new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (W, H), 0, (W, H))
        fx_new, fy_new = new_K[0, 0], new_K[1, 1]
        cx_new, cy_new = new_K[0, 2], new_K[1, 2]
        
        # Undistort images for this camera
        image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"  Undistorting {len(image_files)} images for camera {cid} ({model})...")
        
        # Map for opencv remap
        mapx, mapy = cv2.initUndistortRectifyMap(K, D, None, new_K, (W, H), 5)
        
        for img_name in image_files:
            img_path = os.path.join(images_dir, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                undistorted_img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)
                cv2.imwrite(img_path, undistorted_img)
                
        # Update camera model to PINHOLE (model_id=1, params=[fx, fy, cx, cy])
        updated_cameras[cid] = {
            "id": cid,
            "model_id": 1,
            "model_name": "PINHOLE",
            "width": W,
            "height": H,
            "params": [float(fx_new), float(fy_new), float(cx_new), float(cy_new)]
        }

    # Backup original cameras.bin
    backup_path = os.path.join(sparse_dir, "cameras_orig_backup.bin")
    if not os.path.exists(backup_path):
        os.rename(cameras_bin_path, backup_path)
        
    write_cameras_bin(updated_cameras, cameras_bin_path)
    print(f"Successfully updated {cameras_bin_path} to PINHOLE model.")
    return True

if __name__ == "__main__":
    scenes = ['bonsai', 'chair', 'HCM0421', 'HCM0539', 'HCM0540', 'HCM0644', 'HCM0674']
    for s in scenes:
        if os.path.exists(s):
            undistort_scene(s)
