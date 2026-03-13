"""
train.py - training script for hand gesture recognition
"""

import os
import argparse
import time
import json
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from src.dataloader import get_dataloaders
from src.model import HandGestureMultiTaskNet, BaselineNet, count_parameters
from src.utils import set_seed, compute_iou, compute_mask_iou


class DiceLoss(nn.Module):
    """Dice loss for segmentation handles class imbalance naturally"""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
        
    def forward(self, pred, target):
        pred = torch.sigmoid(pred).view(pred.size(0), -1)
        target = target.view(target.size(0), -1)
        inter = (pred * target).sum(1)
        return 1 - ((2 * inter + self.smooth) / (pred.sum(1) + target.sum(1) + self.smooth)).mean()


class FocalLoss(nn.Module):
    """Focal loss for classification focuses on hard samples"""
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma
    
    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def ciou_loss(pred, target, eps=1e-7):
    """CIoU loss for bounding box regression"""
    import math
    
    p_x1, p_x2 = torch.min(pred[:,0], pred[:,2]), torch.max(pred[:,0], pred[:,2])
    p_y1, p_y2 = torch.min(pred[:,1], pred[:,3]), torch.max(pred[:,1], pred[:,3])
    t_x1, t_y1, t_x2, t_y2 = target[:,0], target[:,1], target[:,2], target[:,3]
    
    i_x1, i_y1 = torch.max(p_x1, t_x1), torch.max(p_y1, t_y1)
    i_x2, i_y2 = torch.min(p_x2, t_x2), torch.min(p_y2, t_y2)
    inter = torch.clamp(i_x2 - i_x1, min=0) * torch.clamp(i_y2 - i_y1, min=0)
    
    p_w, p_h = p_x2 - p_x1, p_y2 - p_y1
    t_w, t_h = t_x2 - t_x1, t_y2 - t_y1
    union = p_w * p_h + t_w * t_h - inter + eps
    iou = inter / union
    
    # centre distance normalised by enclosing box diagonal
    e_x1, e_y1 = torch.min(p_x1, t_x1), torch.min(p_y1, t_y1)
    e_x2, e_y2 = torch.max(p_x2, t_x2), torch.max(p_y2, t_y2)
    c2 = (e_x2 - e_x1)**2 + (e_y2 - e_y1)**2 + eps
    
    p_cx, p_cy = (p_x1 + p_x2) / 2, (p_y1 + p_y2) / 2
    t_cx, t_cy = (t_x1 + t_x2) / 2, (t_y1 + t_y2) / 2
    rho2 = (p_cx - t_cx)**2 + (p_cy - t_cy)**2
    
    # aspect ratio penalty
    v = (4 / math.pi**2) * (torch.atan(t_w/(t_h+eps)) - torch.atan(p_w/(p_h+eps)))**2
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    
    return (1 - iou + rho2/c2 + alpha*v).mean()


class MultiTaskLoss(nn.Module):
    """Combined loss for all three tasks"""
    def __init__(self, seg_weight=1.0, det_weight=2.0, cls_weight=1.0):
        super().__init__()
        self.seg_weight = seg_weight
        self.det_weight = det_weight  # detection weighted higher since bbox regression is harder to learn
        self.cls_weight = cls_weight
        
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.focal = FocalLoss(gamma=2.0)
    
    def forward(self, preds, targets):
        # BCE for per-pixel and Dice for region overlap
        seg_loss = self.bce(preds['mask_logits'], targets['mask']) + self.dice(preds['mask_logits'], targets['mask'])
        det_loss = ciou_loss(preds['bbox'], targets['bbox'])
        cls_loss = self.focal(preds['class_logits'], targets['class_label'])
        
        total = self.seg_weight * seg_loss + self.det_weight * det_loss + self.cls_weight * cls_loss
        
        return total, {
            'total': total.item(),
            'seg': seg_loss.item(),
            'det': det_loss.item(),
            'cls': cls_loss.item()
        }


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses = defaultdict(float)
    cls_correct, cls_total = 0, 0
    det_ious, seg_ious = [], []
    
    for batch in loader:
        inputs = batch['input'].to(device)
        targets = {k: batch[k].to(device) for k in ['mask', 'bbox', 'class_label']}
        
        optimizer.zero_grad()
        preds = model(inputs)
        loss, loss_dict = criterion(preds, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        for k, v in loss_dict.items():
            losses[k] += v
        
        with torch.no_grad():
            pred_cls = preds['class_logits'].argmax(1)
            cls_correct += (pred_cls == targets['class_label']).sum().item()
            cls_total += targets['class_label'].size(0)
            
            det_ious.extend(compute_iou(preds['bbox'], targets['bbox']).cpu().numpy())
            
            pred_mask = (torch.sigmoid(preds['mask_logits']) > 0.5).float()
            if pred_mask.shape[2:] != targets['mask'].shape[2:]:
                pred_mask = nn.functional.interpolate(pred_mask, targets['mask'].shape[2:], mode='nearest')
            seg_ious.extend(compute_mask_iou(pred_mask, targets['mask']).cpu().numpy())
    
    results = {k: v / len(loader) for k, v in losses.items()}
    results['cls_acc'] = cls_correct / cls_total
    results['det_iou'] = np.mean(det_ious)
    results['seg_iou'] = np.mean(seg_ious)
    return results


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    losses = defaultdict(float)
    cls_correct, cls_total = 0, 0
    det_ious, seg_ious = [], []
    
    for batch in loader:
        inputs = batch['input'].to(device)
        targets = {k: batch[k].to(device) for k in ['mask', 'bbox', 'class_label']}
        
        preds = model(inputs)
        _, loss_dict = criterion(preds, targets)
        
        for k, v in loss_dict.items():
            losses[k] += v
        
        pred_cls = preds['class_logits'].argmax(1)
        cls_correct += (pred_cls == targets['class_label']).sum().item()
        cls_total += targets['class_label'].size(0)
        
        det_ious.extend(compute_iou(preds['bbox'], targets['bbox']).cpu().numpy())
        
        pred_mask = (torch.sigmoid(preds['mask_logits']) > 0.5).float()
        if pred_mask.shape[2:] != targets['mask'].shape[2:]:
            pred_mask = nn.functional.interpolate(pred_mask, targets['mask'].shape[2:], mode='nearest')
        seg_ious.extend(compute_mask_iou(pred_mask, targets['mask']).cpu().numpy())
    
    results = {k: v / len(loader) for k, v in losses.items()}
    results['cls_acc'] = cls_correct / cls_total
    results['det_iou'] = np.mean(det_ious)
    results['seg_iou'] = np.mean(seg_ious)
    results['combined'] = (results['cls_acc'] + results['det_iou'] + results['seg_iou']) / 3
    
    return results


def main(args):
    print("Starting training...")
    
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if args.model == "baseline":
        model_name = "baseline"
    elif not args.use_depth:
        model_name = "main_rgb_only"
    else:
        model_name = "main_rgbd"
    
    train_loader, val_loader = get_dataloaders(
        args.data_root, args.img_size, args.batch_size,
        args.val_ratio, args.num_workers, args.seed, args.use_depth
    )
    
    in_ch = 4 if args.use_depth else 3
    if args.model == "main":
        model = HandGestureMultiTaskNet(in_ch, 10, args.base_channels)
    else:
        model = BaselineNet(in_ch, 10, args.base_channels)
    model.to(device)
    print(f"Model: {model_name} | Parameters: {count_parameters(model):,}")
    
    criterion = MultiTaskLoss(seg_weight=1.0, det_weight=2.0, cls_weight=1.0)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    results_dir = os.path.join('results', model_name)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs('weights', exist_ok=True)
    
    best_combined = 0
    patience_counter = 0
    history = []
    
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Loss: {train_metrics['total']:.2f}/{val_metrics['total']:.2f} | "
              f"Cls: {train_metrics['cls_acc']:.2f}/{val_metrics['cls_acc']:.2f} | "
              f"Det: {train_metrics['det_iou']:.2f}/{val_metrics['det_iou']:.2f} | "
              f"Seg: {train_metrics['seg_iou']:.2f}/{val_metrics['seg_iou']:.2f} | "
              f"{time.time()-t0:.0f}s")
        
        history.append({
            'epoch': epoch,
            'train': {k: float(v) for k, v in train_metrics.items()},
            'val': {k: float(v) for k, v in val_metrics.items()},
            'lr': optimizer.param_groups[0]['lr']
        })
        
        if val_metrics['combined'] > best_combined:
            best_combined = val_metrics['combined']
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_combined': float(best_combined),
                'val_metrics': {k: float(v) for k, v in val_metrics.items()}
            }, f'weights/{model_name}.pth')
            print(f"  -> saved (combined: {best_combined:.4f})")
        else:
            patience_counter += 1
        
        if patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    with open(os.path.join(results_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nDone. Best combined: {best_combined:.4f}")
    print(f"Saved to: weights/{model_name}.pth")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="./dataset")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="main", choices=["main", "baseline"])
    p.add_argument("--base_channels", type=int, default=44)
    p.add_argument("--use_depth", action="store_true", default=True)
    p.add_argument("--no_depth", dest="use_depth", action="store_false")
    p.add_argument("--patience", type=int, default=20)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())