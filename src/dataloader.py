"""
dataloader.py - handles loading data and preprocessing
"""

import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.transforms as T

from src.utils import get_dataset_samples, get_test_samples, load_depth_map, mask_to_bbox, CLASS_MAP, set_seed


class HandGestureDataset(Dataset):
    """Dataset for hand gesture images"""
    
    def __init__(self, root_dir, student_list=None, img_size=256, augment=False, use_depth=True):
        self.samples = get_dataset_samples(root_dir, student_list)
        self.img_size = img_size
        self.augment = augment
        self.use_depth = use_depth
        # imagenet stats for normalisation
        self.mean = [0.485, 0.456, 0.406]
        self.std  = [0.229, 0.224, 0.225]
        self.random_erasing = T.RandomErasing(p=0.3, scale=(0.02, 0.15))
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        
        rgb = Image.open(s['rgb_path']).convert('RGB')
        mask = np.array(Image.open(s['mask_path']).convert('L'), dtype=np.uint8)
        
        # load and normalise depth to [0,1] range
        if self.use_depth and s['depth_path'] and s['meta_path']:
            depth = load_depth_map(s['depth_path'], s['meta_path'])
            dmin, dmax = depth.min(), depth.max()
            depth = (depth - dmin) / (dmax - dmin + 1e-6)
            depth = Image.fromarray((depth * 255).astype(np.uint8))
        else:
            depth = Image.fromarray(np.zeros((self.img_size, self.img_size), dtype=np.uint8))
        
        # resize everything to same size
        rgb = TF.resize(rgb, (self.img_size, self.img_size))
        mask = Image.fromarray(mask)
        # nearest interpolation to keep mask values binary
        mask = TF.resize(mask, (self.img_size, self.img_size), interpolation=TF.InterpolationMode.NEAREST)
        depth = TF.resize(depth, (self.img_size, self.img_size), interpolation=TF.InterpolationMode.NEAREST)
        
        # augmentations applied consistently to rgb, mask and depth together
        if self.augment:
            if random.random() > 0.5:
                rgb = TF.hflip(rgb)
                mask = TF.hflip(mask)
                depth = TF.hflip(depth)
            if random.random() > 0.7:
                angle = random.uniform(-15, 15)
                rgb = TF.rotate(rgb, angle)
                mask = TF.rotate(mask, angle)
                depth = TF.rotate(depth, angle)

            # colour jitter only on rgb
            if random.random() > 0.3:
                rgb = TF.adjust_brightness(rgb, random.uniform(0.6, 1.4))
                rgb = TF.adjust_contrast(rgb, random.uniform(0.6, 1.4))
                rgb = TF.adjust_saturation(rgb, random.uniform(0.7, 1.3))
                rgb = TF.adjust_hue(rgb, random.uniform(-0.1, 0.1))
        
        rgb_t = TF.to_tensor(rgb)
        rgb_t = TF.normalize(rgb_t, self.mean, self.std)
        
        # random erasing applied after normalisation
        if self.augment:
            rgb_t = self.random_erasing(rgb_t)
        
        mask_t = torch.from_numpy(np.array(mask) > 127).float().unsqueeze(0)
        depth_t = torch.from_numpy(np.array(depth)).float().unsqueeze(0) / 255.0
        
        # stack depth as 4th channel alongside rgb
        if self.use_depth:
            input_t = torch.cat([rgb_t, depth_t], dim=0)
        else:
            input_t = rgb_t
        
        label = torch.tensor(CLASS_MAP[s['gesture']], dtype=torch.long)
        bbox = mask_to_bbox(mask_t)
        
        return {"input": input_t, "mask": mask_t, "bbox": bbox, "class_label": label}


def split_students(root_dir, val_ratio=0.2, seed=42):
    """Split data into train and val"""
    samples = get_dataset_samples(root_dir)
    students = sorted(list(set(s["student"] for s in samples)))
    random.seed(seed)
    random.shuffle(students)
    
    n_val = max(1, int(len(students) * val_ratio))
    return students[n_val:], students[:n_val]


def get_dataloaders(data_root, img_size=256, batch_size=16, val_ratio=0.2, 
                    num_workers=4, seed=42, use_depth=True):
    """Create train and val dataloaders"""
    set_seed(seed)
    train_students, val_students = split_students(data_root, val_ratio, seed)
    
    train_ds = HandGestureDataset(data_root, train_students, img_size, augment=True, use_depth=use_depth)
    val_ds = HandGestureDataset(data_root, val_students, img_size, augment=False, use_depth=use_depth)
    
    print(f"Split: {len(train_students)} train / {len(val_students)} val students")
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)} samples")
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader


def get_test_loader(data_root, img_size=256, batch_size=16, num_workers=4, use_depth=True):
    """Create test dataloader"""
    ds = HandGestureDataset(data_root, None, img_size, augment=False, use_depth=use_depth)
    ds.samples = get_test_samples(data_root)
    print(f"Test: {len(ds)} samples")
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)