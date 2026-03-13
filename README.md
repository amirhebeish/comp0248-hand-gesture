# COMP0248 Hand Gesture Recognition
Multi-task deep learning for hand gesture recognition from RGB-D images.
The model performs detection, segmentation, and classification simultaneously.
## Setup
```
pip install -r requirements.txt
```
## Training
```
python -m src.train --data_root ../rgb_depth
python -m src.train --data_root ../rgb_depth --no_depth
python -m src.train --data_root ../rgb_depth --model baseline
```
Checkpoints are saved to `weights/`. Training history is saved to `results/`.

## Evaluation
Validation:
```
python -m src.evaluate --data_root ../rgb_depth --checkpoint weights/main_rgbd.pth
python -m src.evaluate --data_root ../rgb_depth --checkpoint weights/main_rgb_only.pth --no_depth
python -m src.evaluate --data_root ../rgb_depth --checkpoint weights/baseline.pth --model baseline
```
Test:
```
python -m src.evaluate --data_root ../test_data --checkpoint weights/main_rgbd.pth --test
python -m src.evaluate --data_root ../test_data --checkpoint weights/main_rgb_only.pth --test --no_depth
python -m src.evaluate --data_root ../test_data --checkpoint weights/baseline.pth --test --model baseline
```
Metrics and predictions are saved to `results/`.

## Visualisation
Main model (val and test):
```
python -m src.visualise --checkpoint weights/main_rgbd.pth --data_root ../rgb_depth
python -m src.visualise --checkpoint weights/main_rgbd.pth --data_root ../test_data --test
```
Baseline and RGB-only (test):
```
python -m src.visualise --checkpoint weights/baseline.pth --data_root ../test_data --test --model baseline
python -m src.visualise --checkpoint weights/main_rgb_only.pth --data_root ../test_data --test --no_depth
```
Figures are saved to `results/figures/`.