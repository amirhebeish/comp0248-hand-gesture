"""
visualise.py - generates plots and figures for the report
"""

import os
import json
import argparse
import random
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src.dataloader import get_dataloaders, get_test_loader
from src.model import HandGestureMultiTaskNet, BaselineNet
from src.utils import CLASS_NAMES


def plot_confusion_matrix(eval_json, output_dir, suffix=''):
    """Plot confusion matrix"""
    with open(eval_json) as f:
        data = json.load(f)
    
    cm = np.array(data['confusion_matrix'])
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-6)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax, matrix, title in [(axes[0], cm, 'Counts'), (axes[1], cm_norm, 'Normalized')]:
        im = ax.imshow(matrix, cmap='Blues')
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                val = f'{int(matrix[i,j])}' if title == 'Counts' else f'{matrix[i,j]:.2f}'
                ax.text(j, i, val, ha='center', va='center', fontsize=7,
                       color='white' if matrix[i,j] > matrix.max()*0.5 else 'black')
        ax.set_title(f'Confusion Matrix ({title})', fontweight='bold')
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Ground Truth')
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    plt.tight_layout()
    fname = f'confusion_matrix{suffix}.png'
    plt.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fname}")


def plot_per_class_metrics(eval_json, output_dir, suffix=''):
    """Plot per-class precision, recall, F1"""
    with open(eval_json) as f:
        data = json.load(f)
    
    report = data['cls_report']
    prec = [report[n]['precision'] for n in CLASS_NAMES]
    rec = [report[n]['recall'] for n in CLASS_NAMES]
    f1 = [report[n]['f1-score'] for n in CLASS_NAMES]
    
    x = np.arange(len(CLASS_NAMES))
    w = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w, prec, w, label='Precision', color='#3498db')
    ax.bar(x, rec, w, label='Recall', color='#2ecc71')
    ax.bar(x + w, f1, w, label='F1', color='#e74c3c')
    
    ax.set_ylabel('Score')
    ax.set_title('Per-Class Classification Metrics', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    fname = f'per_class_metrics{suffix}.png'
    plt.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fname}")


def plot_iou_histograms(npz_path, output_dir, suffix=''):
    """Plot IoU distribution histograms"""
    data = np.load(npz_path)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    ax = axes[0]
    ax.hist(data['det_ious'], bins=25, color='#3498db', edgecolor='white')
    ax.axvline(0.5, color='red', linestyle='--', label='IoU=0.5')
    ax.axvline(np.mean(data['det_ious']), color='green', label=f"Mean={np.mean(data['det_ious']):.3f}")
    ax.set_xlabel('IoU')
    ax.set_ylabel('Frequency')
    ax.set_title('Detection IoU Distribution', fontweight='bold')
    ax.legend()
    
    ax = axes[1]
    ax.hist(data['seg_ious'], bins=25, color='#2ecc71', edgecolor='white')
    ax.axvline(np.mean(data['seg_ious']), color='red', label=f"Mean={np.mean(data['seg_ious']):.3f}")
    ax.set_xlabel('IoU')
    ax.set_ylabel('Frequency')
    ax.set_title('Segmentation IoU Distribution', fontweight='bold')
    ax.legend()
    
    plt.tight_layout()
    fname = f'iou_histograms{suffix}.png'
    plt.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fname}")


def plot_training_curves(history_json, output_dir, model_name='main_rgbd'):
    """Plot training curves"""
    with open(history_json) as f:
        history = json.load(f)
    
    epochs = [h['epoch'] for h in history]
    train_loss = [h['train']['total'] for h in history]
    val_loss = [h['val']['total'] for h in history]
    
    train_cls = [h['train']['cls_acc'] for h in history]
    val_cls = [h['val']['cls_acc'] for h in history]
    train_det = [h['train']['det_iou'] for h in history]
    val_det = [h['val']['det_iou'] for h in history]
    train_seg = [h['train']['seg_iou'] for h in history]
    val_seg = [h['val']['seg_iou'] for h in history]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0][0].plot(epochs, train_loss, 'b-', label='Train')
    axes[0][0].plot(epochs, val_loss, 'r-', label='Val')
    axes[0][0].set_xlabel('Epoch')
    axes[0][0].set_ylabel('Loss')
    axes[0][0].set_title('Total Loss', fontweight='bold')
    axes[0][0].legend()
    axes[0][0].grid(alpha=0.3)
    
    axes[0][1].plot(epochs, train_cls, 'b-', label='Train')
    axes[0][1].plot(epochs, val_cls, 'r-', label='Val')
    axes[0][1].set_xlabel('Epoch')
    axes[0][1].set_ylabel('Accuracy')
    axes[0][1].set_title('Classification Accuracy', fontweight='bold')
    axes[0][1].legend()
    axes[0][1].grid(alpha=0.3)
    axes[0][1].set_ylim(0, 1)
    
    axes[1][0].plot(epochs, train_det, 'b-', label='Train')
    axes[1][0].plot(epochs, val_det, 'r-', label='Val')
    axes[1][0].set_xlabel('Epoch')
    axes[1][0].set_ylabel('IoU')
    axes[1][0].set_title('Detection IoU', fontweight='bold')
    axes[1][0].legend()
    axes[1][0].grid(alpha=0.3)
    axes[1][0].set_ylim(0, 1)
    
    axes[1][1].plot(epochs, train_seg, 'b-', label='Train')
    axes[1][1].plot(epochs, val_seg, 'r-', label='Val')
    axes[1][1].set_xlabel('Epoch')
    axes[1][1].set_ylabel('IoU')
    axes[1][1].set_title('Segmentation IoU', fontweight='bold')
    axes[1][1].legend()
    axes[1][1].grid(alpha=0.3)
    axes[1][1].set_ylim(0, 1)
    
    plt.tight_layout()
    fname = f'training_curves_{model_name}.png'
    plt.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fname}")


@torch.no_grad()
def plot_qualitative_results(checkpoint, data_root, output_dir, model_type="main", 
                             base_channels=44, n_samples=12, use_depth=True, use_test=False):
    """Generate qualitative results"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    in_ch = 4 if use_depth else 3
    if model_type == "main":
        model = HandGestureMultiTaskNet(in_ch, 10, base_channels)
    else:
        model = BaselineNet(in_ch, 10, base_channels)
    model.to(device)
    
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    if use_test:
        loader = get_test_loader(data_root, 256, 4, 0, use_depth)
    else:
        _, loader = get_dataloaders(data_root, 256, 4, 0.2, 0, 42, use_depth)
    
    # collect all predictions
    all_results = []
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    for batch in loader:
        x = batch['input'].to(device)
        gt_bbox = batch['bbox'].numpy()
        gt_cls = batch['class_label'].numpy()
        
        preds = model(x)
        pred_mask = (torch.sigmoid(preds['mask_logits']) > 0.5).float().cpu().numpy()
        pred_bbox = preds['bbox'].cpu().numpy()
        pred_cls = preds['class_logits'].argmax(1).cpu().numpy()
        rgb = (x[:, :3].cpu() * std + mean).numpy()
        
        for i in range(x.size(0)):
            all_results.append({
                'rgb': rgb[i], 'gt_bbox': gt_bbox[i], 'pred_bbox': pred_bbox[i],
                'gt_cls': gt_cls[i], 'pred_cls': pred_cls[i], 'pred_mask': pred_mask[i]
            })
    
    # shuffle
    random.shuffle(all_results)
    
    # pick one correct prediction per gesture class
    selected = []
    seen_gestures = set()
    
    for r in all_results:
        g = r['gt_cls']
        if g not in seen_gestures and r['gt_cls'] == r['pred_cls']:
            selected.append(r)
            seen_gestures.add(g)
        if len(seen_gestures) >= 10:
            break
    
    # wrong predictions to show failure cases
    wrong = [r for r in all_results if r['gt_cls'] != r['pred_cls']]
    random.shuffle(wrong)
    selected.extend(wrong[:n_samples - len(selected)])
    
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, r in enumerate(selected[:n_samples]):
        ax = axes[idx]
        img = np.clip(r['rgb'].transpose(1, 2, 0), 0, 1)
        ax.imshow(img)
        
        H, W = img.shape[:2]
        
        x1, y1, x2, y2 = r['gt_bbox'] * [W, H, W, H]
        ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1, lw=2, ec='lime', fc='none'))
        
        x1, y1, x2, y2 = r['pred_bbox'] * [W, H, W, H]
        ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1, lw=2, ec='red', fc='none', ls='--'))
        
        overlay = np.zeros((H, W, 4))
        overlay[:, :, 0] = 1
        overlay[:, :, 3] = r['pred_mask'][0] * 0.3
        ax.imshow(overlay)
        
        gt_name = CLASS_NAMES[r['gt_cls']]
        pred_name = CLASS_NAMES[r['pred_cls']]
        color = 'green' if r['gt_cls'] == r['pred_cls'] else 'red'
        ax.set_title(f'GT: {gt_name}\nPred: {pred_name}', fontsize=9, color=color)
        ax.axis('off')
    
    suffix = '_test' if use_test else '_val'
    plt.suptitle(f'Qualitative Results (Green=GT, Red=Pred)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    fname = f'qualitative_results{suffix}.png'
    plt.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {fname}")


def main(args):
    print("Generating visualisations...")
    
    if args.model == "baseline":
        model_name = "baseline"
    elif not args.use_depth:
        model_name = "main_rgb_only"
    else:
        model_name = "main_rgbd"
    
    results_dir = os.path.join('results', model_name)
    figures_dir = os.path.join('results', 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    
    eval_suffix = '_test' if args.test else '_val'
    eval_json = os.path.join(results_dir, f'eval{eval_suffix}.json')
    npz_path = os.path.join(results_dir, f'predictions{eval_suffix}.npz')
    history_file = os.path.join(results_dir, 'history.json')
    
    # file naming
    data_suffix = '_test' if args.test else '_val'
    if model_name != 'main_rgbd':
        suffix = f'_{model_name}{data_suffix}'
    else:
        suffix = data_suffix
    
    print("Generating confusion matrix...")
    plot_confusion_matrix(eval_json, figures_dir, suffix)
    print("Generating per-class metrics...")
    plot_per_class_metrics(eval_json, figures_dir, suffix)
    print("Generating IoU histograms...")
    plot_iou_histograms(npz_path, figures_dir, suffix)
    
    if os.path.exists(history_file):
        print("Generating training curves...")
        plot_training_curves(history_file, figures_dir, model_name)
    
    if args.checkpoint and args.data_root:
        # qualitative results for main model only
        if model_name == 'main_rgbd':
            print("Generating qualitative results...")
            plot_qualitative_results(args.checkpoint, args.data_root, figures_dir, 
                                    args.model, args.base_channels, args.n_samples, 
                                    args.use_depth, args.test)
    
    print(f"\nAll figures saved to: {figures_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="main", choices=["main", "baseline"])
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--data_root", default=None)
    p.add_argument("--base_channels", type=int, default=44)
    p.add_argument("--n_samples", type=int, default=12)
    p.add_argument("--use_depth", action="store_true", default=True)
    p.add_argument("--no_depth", dest="use_depth", action="store_false")
    p.add_argument("--test", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())