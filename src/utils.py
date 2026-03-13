"""
utils.py - helper functions for the project
"""

import os
import json
import random
import numpy as np
from pathlib import Path
import torch

# class mapping
CLASS_NAMES = ['call', 'dislike', 'like', 'ok', 'one', 'palm', 'peace', 'rock', 'stop', 'three']
CLASS_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def set_seed(seed=42):
    """Set random seeds"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_dataset_samples(root_dir, student_list=None):
    """Find all samples in the dataset"""
    samples = []
    root = Path(root_dir)
    
    for student_dir in sorted(root.iterdir()):
        if not student_dir.is_dir():
            continue
        if student_list and student_dir.name not in student_list:
            continue
        
        subdirs = [d for d in student_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
        if not subdirs:
            continue
        
        # different folder structures across students
        first_subdir = subdirs[0]
        if first_subdir.name.startswith('G') and '_' in first_subdir.name:
            gesture_root = student_dir
        else:
            gesture_root = first_subdir
        
        for gesture_dir in sorted(gesture_root.iterdir()):
            if not gesture_dir.is_dir():
                continue
            
            # gesture label from folder name
            parts = gesture_dir.name.split('_')
            if len(parts) < 2:
                continue
            label = parts[1].lower().strip()
            if label not in CLASS_MAP:
                continue
            
            for clip_dir in sorted(gesture_dir.iterdir()):
                if not clip_dir.is_dir():
                    continue
                
                annot_dir = clip_dir / 'annotation'
                rgb_dir = clip_dir / 'rgb'
                depth_raw_dir = clip_dir / 'depth_raw'
                meta_path = clip_dir / 'depth_metadata.json'
                
                if not annot_dir.exists() or not rgb_dir.exists():
                    continue
                
                for mask_file in sorted(annot_dir.glob('*.png')):
                    frame_name = mask_file.stem
                    rgb_file = rgb_dir / f"{frame_name}.png"
                    depth_file = depth_raw_dir / f"{frame_name}.npy"
                    
                    if rgb_file.exists():
                        samples.append({
                            'student': student_dir.name,
                            'gesture': label,
                            'rgb_path': str(rgb_file),
                            'mask_path': str(mask_file),
                            'depth_path': str(depth_file) if depth_file.exists() else None,
                            'meta_path': str(meta_path) if meta_path.exists() else None
                        })
    return samples


def get_test_samples(root_dir):
    """Load samples from test data folder"""
    samples = []
    root = Path(root_dir)
    
    for gesture_dir in sorted(root.iterdir()):
        if not gesture_dir.is_dir():
            continue
        parts = gesture_dir.name.split('_')
        if len(parts) < 2:
            continue
        label = parts[1].lower().strip()
        if label not in CLASS_MAP:
            continue
        
        for clip_dir in sorted(gesture_dir.iterdir()):
            if not clip_dir.is_dir():
                continue
            
            annot_dir = clip_dir / 'annotation'
            rgb_dir = clip_dir / 'rgb'
            depth_raw_dir = clip_dir / 'depth_raw'
            meta_path = clip_dir / 'depth_metadata.json'
            
            if not annot_dir.exists() or not rgb_dir.exists():
                continue
            
            for mask_file in sorted(annot_dir.glob('*.png')):
                frame_name = mask_file.stem
                rgb_file = rgb_dir / f"{frame_name}.png"
                depth_file = depth_raw_dir / f"{frame_name}.npy"
                
                if rgb_file.exists():
                    samples.append({
                        'student': 'test',
                        'gesture': label,
                        'rgb_path': str(rgb_file),
                        'mask_path': str(mask_file),
                        'depth_path': str(depth_file) if depth_file.exists() else None,
                        'meta_path': str(meta_path) if meta_path.exists() else None
                    })
    return samples


def load_depth_map(npy_path, meta_path):
    """Load depth map and apply scale from metadata"""
    depth = np.load(npy_path).astype(np.float32)
    try:
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        scale = meta.get('scale', meta.get('depth_scale', 1.0))
    except:
        scale = 1.0
    return depth * float(scale)


def mask_to_bbox(mask):
    """Normalised bbox [x1,y1,x2,y2] from mask"""
    if mask.dim() == 3:
        mask = mask.squeeze(0)
    h, w = mask.shape
    ys, xs = torch.where(mask > 0.5)
    
    if xs.numel() == 0:
        return torch.tensor([0.0, 0.0, 1.0, 1.0])
    
    x1 = xs.min().float() / max(w - 1, 1)
    y1 = ys.min().float() / max(h - 1, 1)
    x2 = xs.max().float() / max(w - 1, 1)
    y2 = ys.max().float() / max(h - 1, 1)
    
    return torch.tensor([x1, y1, x2, y2], dtype=torch.float32)


def compute_iou(pred, target, eps=1e-7):
    """Compute IoU between predicted and target boxes"""
    p_x1, p_x2 = torch.min(pred[:,0], pred[:,2]), torch.max(pred[:,0], pred[:,2])
    p_y1, p_y2 = torch.min(pred[:,1], pred[:,3]), torch.max(pred[:,1], pred[:,3])
    t_x1, t_y1, t_x2, t_y2 = target[:,0], target[:,1], target[:,2], target[:,3]
    
    i_x1, i_y1 = torch.max(p_x1, t_x1), torch.max(p_y1, t_y1)
    i_x2, i_y2 = torch.min(p_x2, t_x2), torch.min(p_y2, t_y2)
    inter = torch.clamp(i_x2 - i_x1, min=0) * torch.clamp(i_y2 - i_y1, min=0)
    
    pred_area = (p_x2 - p_x1) * (p_y2 - p_y1)
    target_area = (t_x2 - t_x1) * (t_y2 - t_y1)
    union = pred_area + target_area - inter + eps
    
    return inter / union


def compute_mask_iou(pred, target, eps=1e-6):
    """Compute IoU between predicted and target masks"""
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection + eps
    return intersection / union


def compute_dice(pred, target, eps=1e-6):
    """Compute Dice coefficient"""
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    return (2 * intersection) / (pred_flat.sum(dim=1) + target_flat.sum(dim=1) + eps)