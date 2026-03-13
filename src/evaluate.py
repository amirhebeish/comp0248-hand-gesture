"""
evaluate.py - runs evaluation and computes metrics
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, classification_report

from src.dataloader import get_dataloaders, get_test_loader
from src.model import HandGestureMultiTaskNet, BaselineNet, count_parameters
from src.utils import CLASS_NAMES, compute_iou, compute_mask_iou, compute_dice


def clean_mask(mask_batch):
    """Post processing to keep only the largest connected component per mask"""
    cleaned = mask_batch.clone()
    for i in range(mask_batch.shape[0]):
        m = mask_batch[i, 0].cpu().numpy()
        if m.sum() == 0:
            continue
        labeled, num_features = ndimage.label(m)
        if num_features <= 1:
            continue
        sizes = ndimage.sum(m, labeled, range(1, num_features + 1))
        largest = np.argmax(sizes) + 1
        cleaned[i, 0] = torch.from_numpy((labeled == largest).astype(np.float32))
    return cleaned


@torch.no_grad()
def evaluate(model, loader, device):
    """Run evaluation"""
    model.eval()
    
    pred_cls, gt_cls = [], []
    det_ious, seg_ious, seg_dices, bg_ious = [], [], [], []
    
    for batch in loader:
        x = batch['input'].to(device)
        gt_mask = batch['mask'].to(device)
        gt_bbox = batch['bbox'].to(device)
        gt_label = batch['class_label'].to(device)
        
        preds = model(x)
        
        pred_cls.extend(preds['class_logits'].argmax(1).cpu().numpy())
        gt_cls.extend(gt_label.cpu().numpy())
        
        det_ious.extend(compute_iou(preds['bbox'], gt_bbox).cpu().numpy())

        # threshold at 0.5 to get binary mask from sigmoid output
        pred_mask = (torch.sigmoid(preds['mask_logits']) > 0.5).float()
        if pred_mask.shape[2:] != gt_mask.shape[2:]:
            pred_mask = nn.functional.interpolate(pred_mask, gt_mask.shape[2:], mode='nearest')
        
        # clean mask removes small disconnected blobs
        pred_mask = clean_mask(pred_mask).to(device)
        
        seg_ious.extend(compute_mask_iou(pred_mask, gt_mask).cpu().numpy())
        seg_dices.extend(compute_dice(pred_mask, gt_mask).cpu().numpy())
        
        # background IoU by inverting both masks
        bg_pred = 1 - pred_mask
        bg_gt = 1 - gt_mask
        bg_ious.extend(compute_mask_iou(bg_pred, bg_gt).cpu().numpy())
    
    return {
        'pred_cls': np.array(pred_cls), 'gt_cls': np.array(gt_cls),
        'det_ious': np.array(det_ious),
        'seg_ious': np.array(seg_ious), 'seg_dices': np.array(seg_dices),
        'bg_ious': np.array(bg_ious)
    }


def compute_metrics(results):
    """Compute all required metrics"""
    pred, gt = results['pred_cls'], results['gt_cls']
    
    metrics = {
        'cls_top1_accuracy': float(accuracy_score(gt, pred)),
        'cls_macro_f1': float(f1_score(gt, pred, average='macro')),
        'confusion_matrix': confusion_matrix(gt, pred).tolist(),
        'cls_report': classification_report(gt, pred, target_names=CLASS_NAMES, output_dict=True),
        
        'det_mean_iou': float(np.mean(results['det_ious'])),
        'det_acc_at_05': float(np.mean(results['det_ious'] >= 0.5)),
        
        'seg_hand_iou': float(np.mean(results['seg_ious'])),
        'seg_bg_iou': float(np.mean(results['bg_ious'])),
        'seg_mean_iou': float((np.mean(results['seg_ious']) + np.mean(results['bg_ious'])) / 2),
        'seg_mean_dice': float(np.mean(results['seg_dices'])),
    }
    
    return metrics


def print_metrics(m):
    """Print results"""
    print("\n--- Classification ---")
    print(f"Top-1 Accuracy: {m['cls_top1_accuracy']:.4f}")
    print(f"Macro F1: {m['cls_macro_f1']:.4f}")
    
    print("\nPer-class:")
    print(f"{'Class':<10} {'Prec':<8} {'Recall':<8} {'F1':<8}")
    for name in CLASS_NAMES:
        r = m['cls_report'][name]
        print(f"{name:<10} {r['precision']:<8.3f} {r['recall']:<8.3f} {r['f1-score']:<8.3f}")
    
    print("\n--- Detection ---")
    print(f"Mean IoU: {m['det_mean_iou']:.4f}")
    print(f"Accuracy@0.5: {m['det_acc_at_05']:.4f}")
    
    print("\n--- Segmentation ---")
    print(f"Hand IoU: {m['seg_hand_iou']:.4f}")
    print(f"Background IoU: {m['seg_bg_iou']:.4f}")
    print(f"Mean IoU (hand/bg): {m['seg_mean_iou']:.4f}")
    print(f"Dice: {m['seg_mean_dice']:.4f}")


def main(args):
    print("Evaluating...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if args.model == "baseline":
        model_name = "baseline"
    elif not args.use_depth:
        model_name = "main_rgb_only"
    else:
        model_name = "main_rgbd"
    
    if args.test:
        val_loader = get_test_loader(args.data_root, args.img_size, args.batch_size, 
                                     args.num_workers, args.use_depth)
    else:
        _, val_loader = get_dataloaders(
            args.data_root, args.img_size, args.batch_size,
            args.val_ratio, args.num_workers, args.seed, args.use_depth
        )
    
    in_ch = 4 if args.use_depth else 3
    if args.model == "main":
        model = HandGestureMultiTaskNet(in_ch, 10, args.base_channels)
    else:
        model = BaselineNet(in_ch, 10, args.base_channels)
    model.to(device)
    
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Loaded: {args.checkpoint}")
    print(f"Model: {model_name} | Params: {count_parameters(model):,}")
    
    results = evaluate(model, val_loader, device)
    metrics = compute_metrics(results)
    print_metrics(metrics)
    
    output_dir = os.path.join('results', model_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # save results
    eval_suffix = '_test' if args.test else '_val'
    
    with open(os.path.join(output_dir, f'eval{eval_suffix}.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    np.savez(os.path.join(output_dir, f'predictions{eval_suffix}.npz'), **results)
    print(f"\nSaved to {output_dir}/")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="../rgb_depth")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="main", choices=["main", "baseline"])
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base_channels", type=int, default=44)
    p.add_argument("--use_depth", action="store_true", default=True)
    p.add_argument("--no_depth", dest="use_depth", action="store_false")
    p.add_argument("--test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())