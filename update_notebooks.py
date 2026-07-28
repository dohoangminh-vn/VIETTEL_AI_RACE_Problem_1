import json

scenes = ['bonsai', 'chair', 'HCM0421', 'HCM0539', 'HCM0540', 'HCM0644', 'HCM0674']

with open('Viettel_AI_Race_Colab_v2_Optimized.ipynb', 'r', encoding='utf-8') as f:
    master_nb = json.load(f)

for scene in scenes:
    nb_copy = json.loads(json.dumps(master_nb))
    # Update title
    nb_copy['cells'][0]['source'] = [
        f"# Viettel AI Race 2026 - Scene: {scene}\n",
        f"**Chỉ huấn luyện 1 scene '{scene}' đơn lẻ (Phiên bản v2 Optimized)**\n\n",
        "Notebook này đã được cải tiến để đạt điểm số tối đa 77+:\n",
        "1. **Tự động Undistort Camera (Khử méo ảnh):** Khử méo ảnh bằng OpenCV và đưa cameras.bin về chuẩn PINHOLE trước khi train.\n",
        "2. **Chính xác Ma trận Chiếu (SimpleCam Alignment):** Hỗ trợ đầy đủ fx, fy, cx, cy lệch tâm trong ma trận P.\n",
        "3. **Tự động Khôi phục (Auto-Resume):** Huấn luyện tự động nhận diện checkpoint cũ khi disconnect."
    ]
    # Update scenes_to_train
    for cell in nb_copy['cells']:
        if cell.get('cell_type') == 'code':
            lines = cell['source']
            new_lines = []
            for line in lines:
                if 'scenes_to_train =' in line:
                    new_lines.append(f"scenes_to_train = ['{scene}']\n")
                else:
                    new_lines.append(line)
            cell['source'] = new_lines

    out_path = f"Viettel_AI_Race_Colab_{scene}.ipynb"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(nb_copy, f, indent=1, ensure_ascii=False)
    print(f"Updated {out_path}")
