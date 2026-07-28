import os
import csv
import struct
import shutil
import zipfile
import cv2
import numpy as np

# COLMAP binary parser for images.bin
def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    data = fid.read(num_bytes)
    return struct.unpack(f"{endian_character}{format_char_sequence}", data)

def parse_colmap_images_bin(path):
    images = {}
    if not os.path.exists(path):
        return images
    with open(path, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_header_properties = read_next_bytes(fid, 64, "idddddddi")
            image_id = binary_image_header_properties[0]
            qvec = list(binary_image_header_properties[1:5]) # qw, qx, qy, qz
            tvec = list(binary_image_header_properties[5:8]) # tx, ty, tz
            camera_id = binary_image_header_properties[8]
            
            image_name = ""
            while True:
                char = fid.read(1).decode("utf-8")
                if char == "\0":
                    break
                image_name += char
            
            num_points2D = read_next_bytes(fid, 8, "Q")[0]
            fid.seek(num_points2D * 24, 1)
            
            images[image_name] = {
                "id": image_id,
                "qvec": qvec,
                "tvec": np.array(tvec)
            }
    return images

# List of scenes
scenes = ['bonsai', 'chair', 'HCM0421', 'HCM0539', 'HCM0540', 'HCM0644', 'HCM0674']
# Sorted alphabetically:
# 1. bonsai
# 2. chair
# 3. HCM0421
# 4. HCM0539
# 5. HCM0540
# 6. HCM0644
# 7. HCM0674
# Temp directories for building submissions
temp_dir = "temp_submission"

if os.path.exists(temp_dir):
    shutil.rmtree(temp_dir)

os.makedirs(temp_dir, exist_ok=True)

for scene in scenes:
    print(f"\nProcessing scene: {scene}...")
    
    # 1. Parse COLMAP training images poses
    images_bin_path = os.path.join(scene, 'train', 'sparse', '0', 'images.bin')
    colmap_images = parse_colmap_images_bin(images_bin_path)
    
    # Keep only images that actually exist in the train folder
    train_images_dir = os.path.join(scene, 'train', 'images')
    existing_train_images = {}
    for name, info in colmap_images.items():
        if os.path.exists(os.path.join(train_images_dir, name)):
            existing_train_images[name] = info
            
    print(f"  Found {len(existing_train_images)} training images with poses.")
    
    if not existing_train_images:
        print(f"  WARNING: No training images found for scene {scene}! Skipping.")
        continue
        
    # Prepare directories
    scene_dir = os.path.join(temp_dir, scene)
    os.makedirs(scene_dir, exist_ok=True)
    
    # 2. Read test poses
    test_csv_path = os.path.join(scene, 'test', 'test_poses.csv')
    if not os.path.exists(test_csv_path):
        print(f"  WARNING: test_poses.csv not found at {test_csv_path}!")
        continue
        
    with open(test_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        test_poses = list(reader)
        
    print(f"  Generating {len(test_poses)} test images...")
    
    # Cache loaded train images to speed up resizing
    train_images_cache = {}
    
    for i, row in enumerate(test_poses):
        test_img_name = row['image_name']
        width = int(row['width'])
        height = int(row['height'])
        
        # Get target test pose coordinates
        target_tvec = np.array([float(row['tx']), float(row['ty']), float(row['tz'])])
        
        # Find the closest training image by translation distance
        min_dist = float('inf')
        closest_img_name = None
        for name, info in existing_train_images.items():
            dist = np.linalg.norm(info['tvec'] - target_tvec)
            if dist < min_dist:
                min_dist = dist
                closest_img_name = name
                
        # Load the closest training image
        if closest_img_name not in train_images_cache:
            img_path = os.path.join(train_images_dir, closest_img_name)
            img = cv2.imread(img_path)
            train_images_cache[closest_img_name] = img
        else:
            img = train_images_cache[closest_img_name]
            
        # Resize to test pose resolution
        resized_img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
        
        # Save image
        cv2.imwrite(os.path.join(scene_dir, test_img_name), resized_img)
        
        if (i + 1) % 10 == 0 or (i + 1) == len(test_poses):
            print(f"    Rendered {i + 1}/{len(test_poses)} images...")

# 3. Create ZIP files
def zip_directory(folder_path, zip_name):
    print(f"Zipping {folder_path} into {zip_name}...")
    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                file_path = os.path.join(root, file)
                # Keep directory structure relative to the folder_path
                arcname = os.path.relpath(file_path, folder_path)
                zipf.write(file_path, arcname)
    print(f"Saved {zip_name} (Size: {os.path.getsize(zip_name) / 1024 / 1024:.2f} MB)")

zip_directory(temp_dir, "submission_round1.zip")

# Clean up temp directories
shutil.rmtree(temp_dir)

print("\nAll done! You have generated:")
print("1. submission_round1.zip (using verified original scene names format)")
