import os
import torch
import json
import numpy as np
import cv2
import torchvision
import argparse
import matplotlib.pyplot as plt
from transformers import AutoModel, AutoImageProcessor
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import box_iou
from torchmetrics.detection.mean_ap import MeanAveragePrecision

CONFIG = {
    "data_root": "./node21",
    "images_dir": "images",
    "test_ann": "Node21_Nodule_Bbox_Ann_test_2.json",
    "checkpoint_path": "current_best.pth", 
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "model_name": "./dinov2_base",
    "target_size": (798, 798),
    "deduplicate": True,
    "iou_threshold": 0.2,       # Hit criteria
    "score_threshold": 0.06,    # Minimum confidence to draw a box
    "num_classes": 2
}

print(f"Running Inference on: {CONFIG['device']}")

class DINOFasterRCNN(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(CONFIG['model_name'])
        
        class BackboneWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
                self.out_channels = model.config.hidden_size
            def forward(self, x):
                outputs = self.model(x)
                patch_tokens = outputs.last_hidden_state[:, 1:, :] 
                B, N, C = patch_tokens.shape
                
                # Dynamic reshape based on input size (Patch Size = 14)
                H, W = x.shape[-2:]
                h_feat, w_feat = H // 14, W // 14
                
                if h_feat * w_feat == N:
                    features = patch_tokens.transpose(1, 2).view(B, C, h_feat, w_feat)
                else:
                    side = int(N ** 0.5) 
                    features = patch_tokens.transpose(1, 2).view(B, C, side, side)
                
                return {"0": features}

        target_h = CONFIG['target_size'][0]
        anchor_generator = AnchorGenerator(
            sizes=((26, 40, 56, 72, 104, 128),),
            aspect_ratios=((1.0),) * 1
        )
        
        roi_pooler = torchvision.ops.MultiScaleRoIAlign(
            featmap_names=['0'], output_size=7, sampling_ratio=2
        )

        self.detector = FasterRCNN(
            backbone=BackboneWrapper(self.backbone),
            num_classes=num_classes,
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler,
            image_mean=[0,0,0], image_std=[1,1,1],
            min_size=target_h, max_size=target_h + 100,
            rpn_batch_size_per_image=256,
            rpn_positive_fraction=0.5,
            rpn_fg_iou_thresh=0.3,
            rpn_bg_iou_thresh=0.1,
            
            box_nms_thresh=0.3,
            box_detections_per_img=5,
            box_score_thresh=0.06
        )

    def forward(self, images, targets=None):
        return self.detector(images, targets)

def calculate_froc(preds, targets, iou_thresh=0.1):
    # preds, targets: lists of dicts with boxes (tensor), scores (tensor), labels
    all_hits = []
    total_gt = 0
    num_images = len(targets)
    for p, t in zip(preds, targets):
        gt_boxes = t["boxes"]
        total_gt += len(gt_boxes)
        if len(p["boxes"]) == 0:
            continue
        scores = p["scores"]
        boxes = p["boxes"]
        idx = torch.argsort(scores, descending=True)
        scores = scores[idx]
        boxes = boxes[idx]
        matched = set()
        for j, pb in enumerate(boxes):
            if len(gt_boxes) == 0:
                all_hits.append((scores[j].item(), 0))
                continue
            ious = box_iou(pb.unsqueeze(0), gt_boxes)[0]
            best_iou, best_idx = torch.max(ious, dim=0)
            if best_iou.item() >= iou_thresh and best_idx.item() not in matched:
                all_hits.append((scores[j].item(), 1))
                matched.add(best_idx.item())
            else:
                all_hits.append((scores[j].item(), 0))
    all_hits.sort(key=lambda x: x[0], reverse=True)
    tps = 0
    fps = 0
    sens_points = []
    fp_points = []
    for score, is_tp in all_hits:
        if is_tp:
            tps += 1
        else:
            fps += 1
        avg_fp = fps / num_images if num_images > 0 else 0.0
        sens = tps / total_gt if total_gt > 0 else 0.0
        sens_points.append(sens)
        fp_points.append(avg_fp)
    avg_fp_final = fp_points[-1] if fp_points else 0.0
    sens_final = sens_points[-1] if sens_points else 0.0
    # FROC AUC from 0 to 8 FP/img
    if not fp_points:
        froc_auc = 0.0
    else:
        import numpy as np
        x = np.array(fp_points, dtype=float)
        y = np.array(sens_points, dtype=float)
        # prepend origin
        x = np.concatenate([[0.0], x])
        y = np.concatenate([[0.0], y])
        # clip to 8
        mask = x <= 8.0
        x = x[mask]
        y = y[mask]
        if x[-1] < 8.0:
            x = np.concatenate([x, [8.0]])
            y = np.concatenate([y, [y[-1]]])
        froc_auc = np.trapezoid(y, x) / 8.0
    diag = {
        "total_gt": total_gt,
        "total_images": num_images,
        "avg_fp_per_img": avg_fp_final,
        "fp_points": fp_points,
        "sens_points": sens_points
    }
    return sens_final, diag, froc_auc

class Node21Dataset(torch.utils.data.Dataset):
    def __init__(self, root, img_dir, ann_file, processor, deduplicate=True):
        self.root = root
        self.img_path = os.path.join(root, img_dir)
        self.processor = processor
        with open(os.path.join(root, ann_file), "r") as f:
            coco = json.load(f)
        images = coco["images"]
        anns = coco["annotations"]
        self.deduplicate = deduplicate

        if deduplicate:
            id_to_name = {img["id"]: img["file_name"] for img in images}

            # Aggregate boxes per file_name (deduplicate repeated images)
            boxes_by_key = {}
            seen_ann = set()
            for ann in anns:
                fn = id_to_name.get(ann["image_id"])
                if fn is None:
                    continue
                key = (fn, tuple(ann["bbox"]))
                if key in seen_ann:
                    continue
                seen_ann.add(key)
                boxes_by_key.setdefault(fn, []).append(ann["bbox"])

            # Unique images by file_name
            seen = {}
            for img in images:
                fn = img["file_name"]
                if fn in seen:
                    continue
                seen[fn] = {
                    "file_name": fn,
                    "height": img["height"],
                    "width": img["width"],
                    "key": fn,
                }
            self.images = sorted(seen.values(), key=lambda x: x["file_name"])
        else:
            # Keep all images and annotations as-is (no deduplication)
            boxes_by_key = {}
            for ann in anns:
                image_id = ann["image_id"]
                boxes_by_key.setdefault(image_id, []).append(ann["bbox"])

            self.images = [
                {
                    "file_name": img["file_name"],
                    "height": img["height"],
                    "width": img["width"],
                    "key": img["id"],
                }
                for img in images
            ]

        self.boxes_by_key = boxes_by_key
        self.image_labels = [1 if img["key"] in boxes_by_key else 0 for img in self.images]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_rec = self.images[idx]
        file_name = img_rec["file_name"]
        img_key = img_rec["key"]
        img_path = os.path.join(self.img_path, file_name)
        image_np = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image_np is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        original_img = image_np.copy()

        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
        
        boxes = []
        for x, y, w, h in self.boxes_by_key.get(img_key, []):
            if w > 0 and h > 0:
                boxes.append([x, y, x + w, y + h])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        
        # Resize logic for model input
        orig_h, orig_w = image_rgb.shape[:2]
        new_h, new_w = CONFIG['target_size']
        image_resized = cv2.resize(image_rgb, (new_w, new_h))
        
        # Process for Model
        inputs = self.processor(images=image_resized, return_tensors="pt", do_resize=False, do_center_crop=False)
        image_tensor = inputs.pixel_values.squeeze(0) 
        
        # Scale boxes for metric calculation
        boxes_scaled = boxes.clone()
        if len(boxes) > 0:
            scale_x = new_w / orig_w
            scale_y = new_h / orig_h
            boxes_scaled[:, 0] *= scale_x
            boxes_scaled[:, 2] *= scale_x
            boxes_scaled[:, 1] *= scale_y
            boxes_scaled[:, 3] *= scale_y
        
        if len(boxes_scaled) == 0:
            boxes_scaled = torch.zeros((0, 4), dtype=torch.float32)

        target = {
            "boxes": boxes_scaled,
            "labels": torch.ones(len(boxes_scaled), dtype=torch.int64),
            "is_positive": torch.tensor([self.image_labels[idx]], dtype=torch.int64)
        }

        return image_tensor, target, original_img, img_rec["file_name"]

def run_inference():
    processor = AutoImageProcessor.from_pretrained(CONFIG['model_name'])

    model = DINOFasterRCNN(num_classes=CONFIG['num_classes'])
    ckpt = torch.load(CONFIG['checkpoint_path'], map_location=CONFIG['device'])
    state_dict = ckpt
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state_dict = ckpt[key]
                break
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        # Handle common "module." prefix from DDP checkpoints
        if isinstance(state_dict, dict) and any(k.startswith("module.") for k in state_dict.keys()):
            stripped = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
            model.load_state_dict(stripped)
        else:
            raise
    model.to(CONFIG['device'])
    model.eval()

    full_dataset = Node21Dataset(
        CONFIG['data_root'],
        CONFIG['images_dir'],
        CONFIG['test_ann'],
        processor,
        deduplicate=CONFIG["deduplicate"],
    )
    loader = torch.utils.data.DataLoader(full_dataset, batch_size=1, shuffle=False)

    results = []
    preds_metric = []
    targets_metric = []

    print(f"Evaluating {len(full_dataset)} images...")

    with torch.no_grad():
        for i, (img, target, orig_img, img_id) in enumerate(loader):
            img = img.to(CONFIG['device'])
            gt_boxes = target["boxes"]
            if gt_boxes.dim() == 3 and gt_boxes.size(0) == 1:
                gt_boxes = gt_boxes.squeeze(0)
            
            output = model(img)[0]
            
            keep = output['scores'] > CONFIG['score_threshold']
            pred_boxes = output['boxes'][keep].cpu()
            scores = output['scores'][keep].cpu()
            
            tp = 0
            fp = 0
            matched_gt = set()
            
            if len(gt_boxes) > 0 and len(pred_boxes) > 0:
                ious = box_iou(pred_boxes, gt_boxes)
                for p_idx, row in enumerate(ious):
                    if row.numel() == 0:
                        fp += 1
                        continue
                    best_iou, gt_idx = row.max(0)
                    if best_iou.item() > CONFIG['iou_threshold'] and gt_idx.item() not in matched_gt:
                        tp += 1
                        matched_gt.add(gt_idx.item())
                    else:
                        fp += 1
            elif len(pred_boxes) > 0:
                fp = len(pred_boxes)
            
            fn = len(gt_boxes) - tp
            
            score = (tp * 1.0) - (fp * 0.5) - (fn * 2.0)
            
            results.append({
                'img_id': img_id[0],
                'orig_img': orig_img[0].numpy(),
                'gt_boxes': gt_boxes,
                'pred_boxes': pred_boxes,
                'scores': scores,
                'stats': (tp, fp, fn),
                'score': score
            })
            
            if i % 50 == 0:
                print(f"Processed {i}/{len(full_dataset)}")

            preds_metric.append({
                "boxes": pred_boxes if pred_boxes.numel() > 0 else torch.zeros((0, 4), dtype=torch.float32),
                "scores": scores if scores.numel() > 0 else torch.zeros((0,), dtype=torch.float32),
                "labels": torch.ones(len(pred_boxes), dtype=torch.int64)
            })
            safe_gt_boxes = gt_boxes if gt_boxes.numel() > 0 else torch.zeros((0, 4), dtype=torch.float32)
            safe_gt_boxes = safe_gt_boxes.reshape(-1, 4)
            targets_metric.append({
                "boxes": safe_gt_boxes,
                "labels": torch.ones(len(safe_gt_boxes), dtype=torch.int64)
            })

    results.sort(key=lambda x: x['score'], reverse=True)
    
    metric_map = MeanAveragePrecision(iou_type="bbox")
    metric_map40 = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.40])
    metric_map.update(preds_metric, targets_metric)
    metric_map40.update(preds_metric, targets_metric)
    map_results = metric_map.compute()
    map_results_40 = metric_map40.compute()

    froc_sens, froc_diag, froc_auc = calculate_froc(preds_metric, targets_metric, iou_thresh=CONFIG["iou_threshold"])

    metrics = {
        "map": map_results["map"].item(),
        "map_40": map_results_40["map"].item(),
        "map_50": map_results["map_50"].item(),
        "map_75": map_results["map_75"].item(),
        "froc_sens_at_avg_fp": froc_sens,
        "froc_avg_fp": froc_diag["avg_fp_per_img"],
        "froc_auc_0_8": froc_auc,
        "froc_total_gt": froc_diag["total_gt"]
    }

    print("\n--- Test Metrics ---")
    print(f"mAP(0.5:0.95): {metrics['map']:.4f} | mAP@40: {metrics['map_40']:.4f} | mAP@50: {metrics['map_50']:.4f} | mAP@75: {metrics['map_75']:.4f}")
    print(f"FROC sens@avgFP ({metrics['froc_avg_fp']:.3f} FP/img): {metrics['froc_sens_at_avg_fp']:.4f} | FROC AUC@0-8 FP/img: {metrics['froc_auc_0_8']:.4f} | GT nodules: {metrics['froc_total_gt']}")

    # Plot FROC curve
    fp_pts = np.array(froc_diag["fp_points"], dtype=float)
    sens_pts = np.array(froc_diag["sens_points"], dtype=float)
    plt.figure()
    plt.plot(fp_pts, sens_pts, marker='o', linestyle='-')
    plt.xlim([0, max(8.0, fp_pts.max() if len(fp_pts)>0 else 1)])
    plt.ylim([0, 1])
    plt.xlabel("False Positives per Image")
    plt.ylabel("Sensitivity")
    plt.title("FROC Curve")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.savefig("froc_curve_test.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved FROC curve to froc_curve_test.png")

    return results[:10], results[-10:], metrics

def save_visual(result_item, title, filename):
    img = result_item['orig_img']
    gt = result_item['gt_boxes']
    if isinstance(gt, torch.Tensor) and gt.dim() == 3 and gt.size(0) == 1:
        gt = gt.squeeze(0)
    pred = result_item['pred_boxes']
    pred = pred.reshape(-1, 4) if pred.numel() > 0 else pred
    stats = result_item['stats'] # TP, FP, FN
    n_gt = len(gt)
    n_pred = len(pred)
    
    plt.figure(figsize=(10, 10))
    plt.imshow(img, cmap='gray')
    ax = plt.gca()
    
    h_orig, w_orig = img.shape
    h_model, w_model = CONFIG['target_size']
    scale_x = w_orig / w_model
    scale_y = h_orig / h_model
    
    # Draw Predictions (Magenta) first
    for box in pred:
        if len(box) != 4:
            continue
        box = (box * torch.tensor([scale_x, scale_y, scale_x, scale_y])).cpu().numpy()
        x, y, x2, y2 = box.astype(float)
        rect = plt.Rectangle((x, y), x2-x, y2-y, fill=False, color='#FF00FF', linewidth=2, linestyle='--', alpha=0.8, label='Pred', zorder=2)
        ax.add_patch(rect)

    # Draw Ground Truth (Green) on top
    for box in gt:
        if len(box) != 4:
            continue
        box = (box * torch.tensor([scale_x, scale_y, scale_x, scale_y])).cpu().numpy()
        x, y, x2, y2 = box.astype(float)
        rect = plt.Rectangle((x, y), x2-x, y2-y, fill=False, color='lime', linewidth=3, label='GT', zorder=3)
        ax.add_patch(rect)
    
    # Add Legend handles manually to avoid duplicates
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color='lime', lw=3),
                    Line2D([0], [0], color='#FF00FF', lw=2, linestyle='--')]
    ax.legend(custom_lines, [f'Ground Truth (n={n_gt})', f'Prediction (n={n_pred})'])

    plt.title(f"{title}\nID: {result_item['img_id']} | GT:{n_gt} Pred:{n_pred}\nTP: {stats[0]} | FP: {stats[1]} | FN: {stats[2]}")
    plt.axis('off')
    plt.savefig(filename)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CONFIG["checkpoint_path"], help="Path to model checkpoint")
    dedup_group = parser.add_mutually_exclusive_group()
    dedup_group.add_argument(
        "--deduplicate",
        dest="deduplicate",
        action="store_true",
        help="Deduplicate repeated images/annotations by file_name",
    )
    dedup_group.add_argument(
        "--no-deduplicate",
        dest="deduplicate",
        action="store_false",
        help="Keep duplicate images/annotations as-is",
    )
    parser.set_defaults(deduplicate=CONFIG["deduplicate"])
    args = parser.parse_args()
    CONFIG["checkpoint_path"] = args.checkpoint
    CONFIG["deduplicate"] = args.deduplicate
    top3, bot3, metrics = run_inference()

    print("\n--- SAVING RESULTS ---")
    for i, res in enumerate(top3):
        save_visual(res, f"TOP #{i+1} RESULT", f"result_top_{i+1}.png")
        print(f"Saved Top {i+1}: Score {res['score']}")
        
    for i, res in enumerate(bot3):
        save_visual(res, f"BOTTOM #{i+1} RESULT", f"result_bot_{i+1}.png")
        print(f"Saved Bottom {i+1}: Score {res['score']}")
