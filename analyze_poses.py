import os
import csv
import struct
import numpy as np

# Helper function to read COLMAP binary files
def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    data = fid.read(num_bytes)
    return struct.unpack(f"{endian_character}{format_char_sequence}", data)

def qvec2rotmat(q):
    # Normalize quaternion
    q = q / np.linalg.norm(q)
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qw*qz, 2*qx*qz + 2*qw*qy],
        [2*qx*qy + 2*qw*qz, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qw*qx],
        [2*qx*qz - 2*qw*qy, 2*qy*qz + 2*qw*qx, 1 - 2*qx**2 - 2*qy**2]
    ])

def get_camera_center_and_dir(qvec, tvec):
    R = qvec2rotmat(qvec)
    # Camera center in world coordinates: C = -R^T * T
    C = -R.T @ tvec
    # Viewing direction in world coordinates (forward vector of camera is Z axis: [0, 0, 1])
    D = R.T[:, 2]
    return C, D

def parse_train_poses(images_bin_path, train_images_dir):
    train_poses = []
    if not os.path.exists(images_bin_path):
        return train_poses
        
    with open(images_bin_path, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_header_properties = read_next_bytes(fid, 64, "idddddddi")
            qvec = np.array(binary_image_header_properties[1:5])
            tvec = np.array(binary_image_header_properties[5:8])
            
            image_name = ""
            while True:
                char = fid.read(1).decode("utf-8")
                if char == "\0":
                    break
                image_name += char
            
            num_points2D = read_next_bytes(fid, 8, "Q")[0]
            fid.seek(num_points2D * 24, 1)
            
            # Check if this image actually exists in train set
            if os.path.exists(os.path.join(train_images_dir, image_name)):
                C, D = get_camera_center_and_dir(qvec, tvec)
                train_poses.append({
                    "name": image_name,
                    "center": C,
                    "dir": D
                })
    return train_poses

def parse_test_poses(test_csv_path):
    test_poses = []
    if not os.path.exists(test_csv_path):
        return test_poses
        
    with open(test_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            qvec = np.array([float(row['qw']), float(row['qx']), float(row['qy']), float(row['qz'])])
            tvec = np.array([float(row['tx']), float(row['ty']), float(row['tz'])])
            C, D = get_camera_center_and_dir(qvec, tvec)
            test_poses.append({
                "name": row['image_name'],
                "center": C,
                "dir": D
            })
    return test_poses

def analyze_scene(scene_name):
    train_bin = f"{scene_name}/train/sparse/0/images.bin"
    train_img_dir = f"{scene_name}/train/images"
    test_csv = f"{scene_name}/test/test_poses.csv"
    
    train_poses = parse_train_poses(train_bin, train_img_dir)
    test_poses = parse_test_poses(test_csv)
    
    if not train_poses or not test_poses:
        return None
        
    train_centers = np.array([p['center'] for p in train_poses])
    test_centers = np.array([p['center'] for p in test_poses])
    
    train_dirs = np.array([p['dir'] for p in train_poses])
    test_dirs = np.array([p['dir'] for p in test_poses])
    
    # Calculate min, max, mean positions
    train_min = np.min(train_centers, axis=0)
    train_max = np.max(train_centers, axis=0)
    train_mean = np.mean(train_centers, axis=0)
    
    test_min = np.min(test_centers, axis=0)
    test_max = np.max(test_centers, axis=0)
    test_mean = np.mean(test_centers, axis=0)
    
    # Distance from each test camera to the closest train camera
    min_dists = []
    cos_sims = []
    for tc in test_poses:
        # Distance
        dists = np.linalg.norm(train_centers - tc['center'], axis=1)
        min_idx = np.argmin(dists)
        min_dists.append(dists[min_idx])
        
        # Cosine similarity of viewing directions
        cos_sim = np.dot(tc['dir'], train_poses[min_idx]['dir'])
        cos_sims.append(cos_sim)
        
    avg_min_dist = np.mean(min_dists)
    max_min_dist = np.max(min_dists)
    
    # Convert cosine similarity to angle in degrees
    avg_angle_diff = np.degrees(np.arccos(np.clip(cos_sims, -1.0, 1.0)))
    mean_angle_diff = np.mean(avg_angle_diff)
    
    # Analyze trajectory: are test cameras inside the train volume?
    # We check if test camera coordinates are within train bounds
    inside_count = 0
    for tc in test_centers:
        if np.all(tc >= train_min) and np.all(tc <= train_max):
            inside_count += 1
    pct_inside = (inside_count / len(test_poses)) * 100
    
    # Check flight trajectory style (e.g. circle vs linear)
    # Circle trajectory: center of circle is approximately the scene center.
    # Look-at point analysis
    # Let's project camera center along viewing direction
    # Intersection of viewing rays can estimate focus point
    return {
        "num_train": len(train_poses),
        "num_test": len(test_poses),
        "train_bounds": (train_min, train_max),
        "test_bounds": (test_min, test_max),
        "avg_min_dist": avg_min_dist,
        "max_min_dist": max_min_dist,
        "mean_angle_diff": mean_angle_diff,
        "pct_inside": pct_inside
    }

scenes = ['bonsai', 'chair', 'HCM0421', 'HCM0539', 'HCM0540', 'HCM0644', 'HCM0674']

print("| Scene | Train size | Test size | Avg Min Dist | Max Min Dist | Avg Angle Diff | Inside Bounds % |")
print("|---|---|---|---|---|---|---|")
for scene in scenes:
    res = analyze_scene(scene)
    if res:
        print(f"| {scene} | {res['num_train']} | {res['num_test']} | {res['avg_min_dist']:.4f} | {res['max_min_dist']:.4f} | {res['mean_angle_diff']:.2f}° | {res['pct_inside']:.1f}% |")
    else:
        print(f"| {scene} | N/A | N/A | N/A | N/A | N/A | N/A |")
