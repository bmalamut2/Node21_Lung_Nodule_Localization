import os
import json
import torch
import numpy as np
import cv2
import albumentations as A
import torchvision
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import AutoModel, AutoImageProcessor
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import box_iou

CONFIG = {
    "data_root": "./node21",       
    "images_dir": "images", 
    "train_ann": "Node21_Nodule_Bbox_Ann_train_2.json",
    "val_ann": None,  
    "batch_size": 32,                       
    "lr_backbone": 1e-5,                   
    "lr_head": 1e-4,                       
    "warmup_steps": 165,                   
    "epochs": 30,
    "checkpoint_every": 5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_classes": 2,                      # Background + Nodule
    "model_name": "./dinov2_base",
    "target_size": (798, 798),           
    "iou_threshold": 0.2,                  
    "seed": 42
}

print(f"Running on: {CONFIG['device']}")

def unique_checkpoint_path(path):
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 1
    while True:
        candidate = f"{root}_{i}{ext}"
        if not os.path.exists(candidate):
            return candidate
        i += 1

def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=10, p=0.5),
        A.RandomBrightnessContrast(p=0.2),
    ], bbox_params=A.BboxParams(format='coco', label_fields=['class_labels']))

class Node21Dataset(Dataset):
    def __init__(self, root, img_dir, ann_file, processor=None, transforms=None):
        self.root = root
        self.img_path = os.path.join(root, img_dir)
        self.processor = processor
        self.transforms = transforms

        with open(os.path.join(root, ann_file), "r") as f:
            coco = json.load(f)

        self.images = sorted(coco["images"], key=lambda x: x["id"])
        anns = coco["annotations"]

        boxes_by_id = {}
        for ann in anns:
            img_id = ann["image_id"]
            boxes_by_id.setdefault(img_id, []).append(ann["bbox"])  # [x, y, w, h]

        self.boxes_by_id = boxes_by_id
        self.image_labels = []
        for img in self.images:
            img_id = img["id"]
            has_box = 1 if img_id in boxes_by_id else 0
            self.image_labels.append(has_box)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_rec = self.images[idx]
        file_name = img_rec["file_name"]
        image_path = os.path.join(self.img_path, file_name)

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        image_np = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image_np is None:
            raise FileNotFoundError(f"Failed to load image: {image_path}")

        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)

        boxes_coco = self.boxes_by_id.get(img_rec["id"], [])
        labels = [1] * len(boxes_coco)

        # Apply Augmentations
        if self.transforms:
            transformed = self.transforms(image=image_rgb, bboxes=boxes_coco, class_labels=labels)
            image_rgb = transformed['image']
            boxes_coco = transformed['bboxes']
            labels = transformed['class_labels']
            
        boxes = []
        for item in boxes_coco:
            x, y, w, h = item
            boxes.append([x, y, x + w, y + h])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        orig_h, orig_w = image_rgb.shape[:2]
        new_h, new_w = CONFIG['target_size']
        image_resized = cv2.resize(image_rgb, (new_w, new_h))
        
        if len(boxes) > 0:
            scale_x = new_w / orig_w
            scale_y = new_h / orig_h
            
            boxes[:, 0] *= scale_x
            boxes[:, 2] *= scale_x
            boxes[:, 1] *= scale_y
            boxes[:, 3] *= scale_y
            
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[keep]
            labels = labels[keep]

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        inputs = self.processor(images=image_resized, return_tensors="pt", do_resize=False, do_center_crop=False)
        image_tensor = inputs.pixel_values.squeeze(0) 

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([idx])
        target["is_positive"] = torch.tensor([self.image_labels[idx]], dtype=torch.int64)

        return image_tensor, target

def collate_fn(batch):
    return tuple(zip(*batch))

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
                    # Fallback for square or unexpected shapes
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

            box_fg_iou_thresh=0.5,
            box_bg_iou_thresh=0.4,

            box_detections_per_img=7,
            box_nms_thresh=0.1,
            box_score_thresh=0.06
        )

    def forward(self, images, targets=None):
        return self.detector(images, targets)

def calculate_froc_score(all_preds, all_gts, iou_thresh=0.1):
    detected_hits = [] 
    total_gt_nodules = 0
    total_images = len(all_gts)
    total_tps = 0
    total_fps = 0

    for i in range(total_images):
        gt_boxes = all_gts[i]['boxes'].to('cpu')
        pred_boxes = torch.as_tensor(all_preds[i]['boxes'], device='cpu')
        pred_scores = torch.as_tensor(all_preds[i]['scores'], device='cpu')
        
        total_gt_nodules += len(gt_boxes)
        
        if len(pred_boxes) == 0:
             continue
            
        # Sort preds by confidence
        sorted_idxs = torch.argsort(pred_scores, descending=True)
        pred_boxes = pred_boxes[sorted_idxs]
        pred_scores = pred_scores[sorted_idxs]

        matched_gt = set()
        
        for j, p_box in enumerate(pred_boxes):
            # If we have no GT boxes, everything is False Positive
            if len(gt_boxes) == 0:
                detected_hits.append((pred_scores[j], 0))
                total_fps += 1
                continue
            
            # Calculate IoU with all GT boxes
            p_tensor = p_box.unsqueeze(0)
            g_tensor = gt_boxes
            ious = box_iou(p_tensor, g_tensor)[0] # (num_gt,)
            
            if len(ious) > 0:
                best_iou = torch.max(ious).item()
                best_gt_idx = torch.argmax(ious).item()
            else:
                best_iou = -1
                best_gt_idx = -1
            
            if best_iou >= iou_thresh and best_gt_idx not in matched_gt:
                detected_hits.append((pred_scores[j].item(), 1)) # TP
                matched_gt.add(best_gt_idx)
                total_tps += 1
            else:
                detected_hits.append((pred_scores[j].item(), 0)) # FP
                total_fps += 1

    detected_hits.sort(key=lambda x: x[0], reverse=True)

    tps = 0
    fps = 0
    froc_map = {}
    checkpoints = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    
    for score, is_tp in detected_hits:
        if is_tp:
             tps += 1
        else:
             fps += 1
        
        avg_fps = fps / total_images
        sensitivity = tps / total_gt_nodules if total_gt_nodules > 0 else 0
        
        for c in checkpoints:
            if avg_fps >= c and c not in froc_map:
                froc_map[c] = sensitivity

    for c in checkpoints:
        if c not in froc_map:
             froc_map[c] = froc_map.get(c/2, 0.0) # simple fallback

    # Average FP per image over all detections
    final_avg_fp = fps / total_images if total_images > 0 else 0.0
    
    sens_at_avg_fp = total_tps / total_gt_nodules if total_gt_nodules > 0 else 0.0

    diag = {
        "total_gt": total_gt_nodules,
        "total_images": total_images,
        "hits": len(detected_hits),
        "tps": total_tps,
        "fps": total_fps,
        "avg_fp_per_img": final_avg_fp,
        "sens_at_avg_fp": sens_at_avg_fp,
    }
    return froc_map.get(1.0, 0.0), diag  

def evaluate_model(model, val_loader, device):
    model.train()
    val_loss = 0.0
    val_pos_images = 0
    val_total_images = 0
    val_pos_boxes = 0
    val_total_boxes = 0
    with torch.no_grad():
        for images, targets in val_loader:
            images = list(img.to(device) for img in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            val_loss += sum(loss for loss in loss_dict.values()).item()
            
            # Track GT stats for reporting
            for t in targets:
                num_gt = len(t["boxes"])
                val_total_images += 1
                if t["is_positive"].item() == 1:
                    val_pos_images += 1
                    val_pos_boxes += num_gt
                val_total_boxes += num_gt
    
    avg_val_loss = val_loss / len(val_loader)
    
    model.eval()
    all_preds = []
    all_gts = []
    metric_map = MeanAveragePrecision(iou_type="bbox")
    metric_map40 = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.40])
    
    print("Generating predictions for FROC and mAP...")
    total_pred_boxes = 0
    all_max_ious = [] 
    total_pred_boxes_pos = 0
    total_images_pos = 0
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = list(img.to(device) for img in images)
            outputs = model(images)
            
            tm_preds = []
            tm_targets = []

            for i, output in enumerate(outputs):
                num_boxes = len(output['boxes'])
                total_pred_boxes += num_boxes
                
                # Track per-positive-image prediction counts
                if targets[i]["is_positive"].item() == 1:
                    total_pred_boxes_pos += num_boxes
                    total_images_pos += 1
                
                gt_boxes = targets[i]['boxes'].cpu()
                pred_boxes = output['boxes'].cpu()
                
                if len(gt_boxes) > 0:
                    if len(pred_boxes) > 0:
                        ious = box_iou(gt_boxes, pred_boxes) # (N_gt, N_pred)
                        max_ious, _ = ious.max(dim=1) # Best overlap for each GT
                        all_max_ious.extend(max_ious.numpy().tolist())
                    else:
                        all_max_ious.extend([0.0] * len(gt_boxes)) # Missed
                
                # FROC accumulation
                all_preds.append({
                    'boxes': output['boxes'].cpu().numpy(),
                    'scores': output['scores'].cpu().numpy()
                })
                all_gts.append({
                    'boxes': targets[i]['boxes']
                })
                
                # mAP accumulation
                tm_preds.append({
                    k: v.cpu() for k, v in output.items()
                })
                tm_targets.append({
                    k: v.cpu() for k, v in targets[i].items()
                })
            
            metric_map.update(tm_preds, tm_targets)
            metric_map40.update(tm_preds, tm_targets)
    
    froc_score, froc_diag = calculate_froc_score(all_preds, all_gts, iou_thresh=CONFIG['iou_threshold'])
    print(f"FROC diag: GT={froc_diag['total_gt']} imgs={froc_diag['total_images']} hits={froc_diag['hits']} TPs={froc_diag['tps']} FPs={froc_diag['fps']} avgFP/img={froc_diag['avg_fp_per_img']:.3f}")
    map_results = metric_map.compute()
    map_results_40 = metric_map40.compute()
    
    maps = {
        'map': map_results['map'].item(),         
        'map_50': map_results['map_50'].item(),   
        'map_75': map_results['map_75'].item(),   
        'map_40': map_results_40['map'].item()
    }
    
    avg_boxes = total_pred_boxes / len(all_gts) if len(all_gts) > 0 else 0.0
    avg_boxes_pos = total_pred_boxes_pos / total_images_pos if total_images_pos > 0 else 0.0
    avg_iou = np.mean(all_max_ious) if len(all_max_ious) > 0 else 0.0
    
    val_pos_rate = val_pos_images / val_total_images if val_total_images > 0 else 0.0
    val_froc = froc_diag.get('sens_at_avg_fp', froc_score)
    return avg_val_loss, val_froc, maps, avg_boxes, avg_boxes_pos, avg_iou, val_pos_rate

def main():
    torch.manual_seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])

    processor = AutoImageProcessor.from_pretrained(CONFIG['model_name'])

    # Build train/val datasets from provided COCO-style splits
    dataset_train = Node21Dataset(
        CONFIG['data_root'], 
        CONFIG['images_dir'], 
        CONFIG['train_ann'], 
        processor, 
        transforms=get_train_transforms()
    )
    if CONFIG["val_ann"] is None:
        # Derive 90/10 split from the training JSON
        n = len(dataset_train)
        train_size = int(0.9 * n)
        val_size = n - train_size
        generator = torch.Generator().manual_seed(CONFIG["seed"])
        perm = torch.randperm(n, generator=generator)
        train_indices = perm[:train_size].tolist()
        val_indices = perm[train_size:].tolist()

        # Remove duplicate images from validation (by file_name), including overlap with train
        train_file_names = {
            dataset_train.images[idx]["file_name"] for idx in train_indices
        }
        seen_val_file_names = set()
        filtered_val_indices = []
        for idx in val_indices:
            file_name = dataset_train.images[idx]["file_name"]
            if file_name in train_file_names:
                continue
            if file_name in seen_val_file_names:
                continue
            seen_val_file_names.add(file_name)
            filtered_val_indices.append(idx)
        val_indices = filtered_val_indices

        # Build datasets with/without augmentation
        dataset_train_split = dataset_train
        dataset_val_split = Node21Dataset(
            CONFIG['data_root'], 
            CONFIG['images_dir'], 
            CONFIG['train_ann'], 
            processor, 
            transforms=None
        )
        train_ds = torch.utils.data.Subset(dataset_train_split, train_indices)
        val_ds = torch.utils.data.Subset(dataset_val_split, val_indices)
    else:
        dataset_val = Node21Dataset(
            CONFIG['data_root'], 
            CONFIG['images_dir'], 
            CONFIG['val_ann'], 
            processor, 
            transforms=None
        )
        train_ds = dataset_train
        val_ds = dataset_val

    # Weighted Sampler to handle class imbalance
    targets = []
    print("Calculating sampler weights...")
    
    for idx in range(len(train_ds)):
        original_idx = train_ds.indices[idx]
        has_nodule = dataset_train.image_labels[original_idx] == 1
        targets.append(1 if has_nodule else 0)
        
    targets = torch.tensor(targets)
    class_sample_count = torch.tensor([(targets == 0).sum(), (targets == 1).sum()])
    weight = 1. / class_sample_count.float()
    samples_weight = torch.tensor([weight[t] for t in targets])
    sampler = WeightedRandomSampler(samples_weight, len(samples_weight))
    
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], sampler=sampler, shuffle=False, collate_fn=collate_fn, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'], shuffle=False, collate_fn=collate_fn, num_workers=2)

    print(f"Loading {CONFIG['model_name']}...")
    model = DINOFasterRCNN(num_classes=CONFIG['num_classes'])
    model.to(CONFIG['device'])

    backbone_ids = {id(p) for p in model.backbone.parameters()}
    head_params = [p for p in model.detector.parameters() if id(p) not in backbone_ids]

    # Differential Learning Rates
    params = [
        {"params": model.backbone.parameters(), "lr": CONFIG['lr_backbone']},
        {"params": head_params, "lr": CONFIG['lr_head']}
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=1e-4) 
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]  
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

    lowest_val_loss = float('inf')
    train_loss_history = []
    val_loss_history = []
    froc_history = []
    print("Starting Training...")

    # Resume support
    start_epoch = 0
    resume_path = "latest_checkpoint.pth"
    if os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=CONFIG['device'])
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'lr_scheduler_state_dict' in ckpt:
            lr_scheduler.load_state_dict(ckpt['lr_scheduler_state_dict'])
        start_epoch = ckpt.get('epoch', -1) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    global_step = start_epoch * len(train_loader)
    for epoch in range(start_epoch, CONFIG['epochs']):
        model.train()
        epoch_loss = 0
        epoch_pos_count = 0
        epoch_total_count = 0
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            # Warmup LR
            if global_step < CONFIG["warmup_steps"]:
                scale = (global_step + 1) / CONFIG["warmup_steps"]
                for pg, base_lr in zip(optimizer.param_groups, base_lrs):
                    pg["lr"] = base_lr * scale

            images = list(image.to(CONFIG['device']) for image in images)
            targets = [{k: v.to(CONFIG['device']) for k, v in t.items()} for t in targets]
            
            batch_pos = sum(1 for t in targets if t["is_positive"].item() == 1)
            epoch_pos_count += batch_pos
            epoch_total_count += len(targets)

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Stabilize training
            optimizer.step()
            
            epoch_loss += losses.item()
            global_step += 1
            
            if batch_idx % 10 == 0:
                print(f"Ep {epoch+1} [{batch_idx}/{len(train_loader)}] Loss: {losses.item():.4f}")

        val_loss, val_froc, val_maps, val_avg_boxes, val_avg_boxes_pos, val_avg_iou, val_pos_rate = evaluate_model(model, val_loader, CONFIG['device'])
        lr_scheduler.step()
        
        avg_train_loss = epoch_loss / len(train_loader)
        epoch_pos_pct = 100.0 * epoch_pos_count / epoch_total_count if epoch_total_count > 0 else 0.0
        print(f"\n>>> EPOCH {epoch+1} RESULT: Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | FROC: {val_froc:.4f} | Avg Boxes/Img: {val_avg_boxes:.2f} | Avg Boxes/Pos Img: {val_avg_boxes_pos:.2f}")
        print(f"    mAP(0.5:0.95): {val_maps['map']:.4f} | mAP@40: {val_maps['map_40']:.4f} | mAP@50: {val_maps['map_50']:.4f} | mAP@75: {val_maps['map_75']:.4f} | Avg Max IoU: {val_avg_iou:.4f} | Pos Img Rate: {val_pos_rate:.3f}")
        print(f"    Train Batch Balance: {epoch_pos_pct:.1f}% pos / {100.0 - epoch_pos_pct:.1f}% neg")

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(val_loss)
        froc_history.append(val_froc)
        
        if 'map_history' not in locals():
            map_history = []
        map_history.append(val_maps['map_50']) 
        
        # Save Best Model
        save_best = False
        if val_loss < lowest_val_loss:
            lowest_val_loss = val_loss
            save_best = True
        
        checkpoint_state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'lr_scheduler_state_dict': lr_scheduler.state_dict(),
            'loss': epoch_loss,
        }

        if save_best:
            best_map40 = val_maps['map_40']
            best_map50_at_best = val_maps['map_50']
            best_map75_at_best = val_maps['map_75']
            torch.save(model.state_dict(), "best_node21_dino.pth")
            torch.save(checkpoint_state, "best_checkpoint.pth")
            print(">>> New Best Model Saved (by validation loss) <<<")

        # Save Periodic Checkpoint (do not overwrite)
        checkpoint_every = CONFIG.get("checkpoint_every", 0)
        if checkpoint_every and (epoch + 1) % checkpoint_every == 0:
            ckpt_path = f"checkpoint_epoch_{epoch+1}.pth"
            ckpt_path = unique_checkpoint_path(ckpt_path)
            torch.save(checkpoint_state, ckpt_path)
            print(f">>> Checkpoint saved: {ckpt_path} <<<")
        
        # Save Latest Checkpoint
        torch.save(checkpoint_state, "latest_checkpoint.pth")
        print("--------------------------------------------------\n")

if __name__ == "__main__":
    main()
