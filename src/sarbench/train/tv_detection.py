from __future__ import annotations

import json
import math
import random
from pathlib import Path


def build_model(model_config: dict, num_classes: int = 2):
    import torchvision
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT", min_size=model_config["input_size"], max_size=model_config["input_size"],
                                       box_detections_per_img=model_config.get("max_det", 300), box_score_thresh=0.001)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    model._tv_version = torchvision.__version__
    return model


class CocoTiles:
    def __init__(self, json_path: Path, train: bool, limit: int | None = None):
        self.coco = json.loads(json_path.read_text())
        self.image_records = self.coco["images"][:limit] if limit else self.coco["images"]
        self.boxes_by_image: dict[int, list] = {}
        for annotation in self.coco["annotations"]:
            self.boxes_by_image.setdefault(annotation["image_id"], []).append(annotation["bbox"])
        self.train = train

    def __len__(self):
        return len(self.image_records)

    def __getitem__(self, index):
        import torch
        from torchvision.io import ImageReadMode, read_image
        image_record = self.image_records[index]
        image = read_image(image_record["file_name"], ImageReadMode.RGB).float() / 255.0
        boxes = torch.tensor([[left, top, left + width, top + height] for left, top, width, height in self.boxes_by_image.get(image_record["id"], [])],
                         dtype=torch.float32).reshape(-1, 4)
        if self.train and random.random() < 0.5:
            image = image.flip(-1)
            image_width = image.shape[-1]
            boxes = torch.stack([image_width - boxes[:, 2], boxes[:, 1], image_width - boxes[:, 0], boxes[:, 3]], 1) if len(boxes) else boxes
        return image, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64), "image_id": image_record["id"]}


def collate(samples):
    return tuple(zip(*samples))


def train(coco_dir: Path, out_dir: Path, model_config: dict, seed: int, epochs: int = 24, batch: int = 8,
          workers: int = 8, limit: int | None = None, base_lr: float = 0.02) -> Path:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from ..eval.matching import Rule, match_image
    from ..eval.metrics import average_precision

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = build_model(model_config).to(device)
    train_set = CocoTiles(coco_dir / "train.json", True, limit)
    val_set = CocoTiles(coco_dir / "val.json", False, limit)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=workers, collate_fn=collate, generator=generator)
    val_loader = DataLoader(val_set, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=collate)
    params = [param for param in model.parameters() if param.requires_grad]
    learning_rate = base_lr * batch / 16
    optimizer = torch.optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)
    milestones = [math.ceil(epochs * 2 / 3), math.ceil(epochs * 8 / 9)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda")
    best_ap50, best_path, history = -1.0, out_dir / "best.pt", []
    for epoch in range(epochs):
        model.train()
        for iteration, (images, targets) in enumerate(train_loader):
            if epoch == 0 and iteration < 1000:
                for param_group in optimizer.param_groups:
                    param_group["lr"] = learning_rate * (0.001 + 0.999 * iteration / 1000)
            images = [image.to(device) for image in images]
            targets = [{key: (value.to(device) if hasattr(value, "to") else value) for key, value in target.items()} for target in targets]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = sum(model(images, targets).values())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        model.eval()
        records = []
        with torch.no_grad():
            for images, targets in val_loader:
                predictions = model([image.to(device) for image in images])
                for prediction, target in zip(predictions, targets):
                    records.append(match_image(target["image_id"], "", target["boxes"].tolist(), [],
                                            prediction["boxes"].cpu().tolist(), prediction["scores"].cpu().tolist(), Rule("iou", 0.5)))
        val_ap50 = average_precision(records) or 0.0
        history.append({"epoch": epoch + 1, "val_ap50_tiles": val_ap50, "lr": optimizer.param_groups[0]["lr"]})
        (out_dir / "log.json").write_text(json.dumps(history, indent=2))
        if val_ap50 > best_ap50:
            best_ap50 = val_ap50
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_ap50_tiles": val_ap50}, best_path)
    return best_path
