Bắt đầu huấn luyện scene: HCM0421
==================================================
2026-07-26 10:38:05.562184: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 AVX512F FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
Optimizing /content/drive/MyDrive/VAR2026/checkpoints/HCM0421
Traceback (most recent call last):
  File "/content/gaussian-splatting/train.py", line 282, in <module>
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
  File "/content/gaussian-splatting/train.py", line 51, in training
    scene = Scene(dataset, gaussians)
            ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/__init__.py", line 44, in __init__
    scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.depths, args.eval, args.train_test_exp)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/dataset_readers.py", line 194, in readColmapSceneInfo
    cam_infos_unsorted = readColmapCameras(
                         ^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/dataset_readers.py", line 98, in readColmapCameras
    assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"
           ^^^^^
AssertionError: Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!
==================================================
Bắt đầu huấn luyện scene: HCM0539
==================================================
2026-07-26 10:38:16.935317: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 AVX512F FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
Optimizing /content/drive/MyDrive/VAR2026/checkpoints/HCM0539
Traceback (most recent call last):
  File "/content/gaussian-splatting/train.py", line 282, in <module>
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
  File "/content/gaussian-splatting/train.py", line 51, in training
    scene = Scene(dataset, gaussians)
            ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/__init__.py", line 44, in __init__
    scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.depths, args.eval, args.train_test_exp)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/dataset_readers.py", line 194, in readColmapSceneInfo
    cam_infos_unsorted = readColmapCameras(
                         ^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/dataset_readers.py", line 98, in readColmapCameras
    assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"
           ^^^^^
AssertionError: Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!
==================================================
Bắt đầu huấn luyện scene: HCM0540
==================================================
2026-07-26 10:38:27.698715: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 AVX512F FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
Optimizing /content/drive/MyDrive/VAR2026/checkpoints/HCM0540
Traceback (most recent call last):
  File "/content/gaussian-splatting/train.py", line 282, in <module>
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
  File "/content/gaussian-splatting/train.py", line 51, in training
    scene = Scene(dataset, gaussians)
            ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/__init__.py", line 44, in __init__
    scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.depths, args.eval, args.train_test_exp)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/dataset_readers.py", line 194, in readColmapSceneInfo
    cam_infos_unsorted = readColmapCameras(
                         ^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/dataset_readers.py", line 98, in readColmapCameras
    assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"
           ^^^^^
AssertionError: Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!
==================================================
Bắt đầu huấn luyện scene: HCM0644
==================================================
2026-07-26 10:38:38.226497: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 AVX512F FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
Exception ignored in: <function _xla_gc_callback at 0x7f5282584040>
Traceback (most recent call last):
  File "/usr/local/lib/python3.12/dist-packages/jax/_src/lib/__init__.py", line 127, in _xla_gc_callback
    def _xla_gc_callback(*args):
    
KeyboardInterrupt: 
Optimizing /content/drive/MyDrive/VAR2026/checkpoints/HCM0644
Traceback (most recent call last):
  File "/content/gaussian-splatting/train.py", line 282, in <module>
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
  File "/content/gaussian-splatting/train.py", line 51, in training
    scene = Scene(dataset, gaussians)
            ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/__init__.py", line 44, in __init__
    scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.depths, args.eval, args.train_test_exp)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/dataset_readers.py", line 194, in readColmapSceneInfo
    cam_infos_unsorted = readColmapCameras(
                         ^^^^^^^^^^^^^^^^^^
  File "/content/gaussian-splatting/scene/dataset_readers.py", line 98, in readColmapCameras
    assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"
           ^^^^^
AssertionError: Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!