import torch
import torch.nn.functional as F
from torchvision.ops import nms


def compute_iou(box1, box2):
    """Compute IoU between two boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / (union + 1e-6)


def compute_ap(predictions, ground_truths, iou_threshold=0.25):
    """Compute COCO-style AP for a single class."""
    if len(ground_truths) == 0:
        return None
    if len(predictions) == 0:
        return 0.0

    predictions = sorted(predictions, key=lambda x: x[1], reverse=True)
    matched = [False] * len(ground_truths)
    tp, fp = [], []

    for pred_box, pred_score in predictions:
        max_iou, max_idx = 0, -1
        for gt_idx, gt_box in enumerate(ground_truths):
            if matched[gt_idx]:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > max_iou:
                max_iou = iou
                max_idx = gt_idx
        if max_iou >= iou_threshold and max_idx >= 0:
            matched[max_idx] = True
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)

    import numpy as np
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    recalls = tp_cumsum / len(ground_truths)
    precisions = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, 1e-10)

    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = np.maximum(precisions[i], precisions[i + 1])

    indices = np.where(recalls[1:] != recalls[:-1])[0] + 1
    ap = np.sum((recalls[indices] - recalls[indices - 1]) * precisions[indices])
    return float(ap)


class FewShotDetector:
    """Few-shot detector that reuses Faster R-CNN proposals and prototypical matching."""

    def __init__(self, model, conf_threshold=0.3, nms_threshold=0.5,
                 max_proposals=500, use_background=True):
        self.model = model
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.max_proposals = max_proposals
        self.use_background = use_background

    def detect(self, image, support_set, device='cpu'):
        """Detect objects in a query image via cosine similarity to support prototypes."""
        self.model.eval()

        with torch.no_grad():
            query = image.unsqueeze(0).to(device)
            import config as cfg
            use_amp = getattr(cfg, 'USE_AMP', False) and device == 'cuda'
            chunk_size_frozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_FROZEN', 4)
            chunk_size_unfrozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_UNFROZEN', 2)

            features, image_sizes, proposals = self.model.feature_extractor(query, return_proposals=True)
            features_dict = features if isinstance(features, dict) else {"0": features}

            if proposals is None or len(proposals) == 0 or proposals[0].numel() == 0:
                return {
                    'boxes': torch.zeros((0, 4)),
                    'labels': torch.zeros((0,), dtype=torch.long),
                    'scores': torch.zeros((0,))
                }

            proposals = [proposals[0][:self.max_proposals].to(device)]
            embeddings = self.model.feature_extractor.extract_roi_features(
                features_dict,
                proposals,
                image_sizes
            )

            if embeddings.numel() == 0:
                return {
                    'boxes': torch.zeros((0, 4)),
                    'labels': torch.zeros((0,), dtype=torch.long),
                    'scores': torch.zeros((0,))
                }

            prototypes = support_set['prototypes'].to(device)
            prototypes = F.normalize(prototypes, p=2, dim=1)

            similarities = embeddings @ prototypes.t()
            probs = F.softmax(similarities / cfg.TEMPERATURE, dim=1)

            if self.use_background and prototypes.size(0) > len(support_set.get('class_names', [])):
                n_fg = prototypes.size(0) - 1
                fg_scores = probs[:, :n_fg]
                bg_scores = probs[:, n_fg:]
                confidences, pred_labels = fg_scores.max(dim=1)
                keep = (confidences > bg_scores.squeeze(-1)) & (confidences > self.conf_threshold)
            else:
                confidences, pred_labels = probs.max(dim=1)
                keep = confidences > self.conf_threshold

            if keep.sum() == 0:
                return {
                    'boxes': torch.zeros((0, 4)),
                    'labels': torch.zeros((0,), dtype=torch.long),
                    'scores': torch.zeros((0,))
                }

            filtered_boxes = proposals[0][keep]
            filtered_labels = pred_labels[keep]
            filtered_scores = confidences[keep]

            final_boxes = []
            final_labels = []
            final_scores = []
            max_per_class = 50

            for class_id in torch.unique(filtered_labels):
                mask = filtered_labels == class_id
                class_boxes = filtered_boxes[mask]
                class_scores = filtered_scores[mask]

                if len(class_scores) > max_per_class * 2:
                    top_idx = torch.topk(class_scores, min(max_per_class * 2, len(class_scores))).indices
                    class_boxes = class_boxes[top_idx]
                    class_scores = class_scores[top_idx]

                keep_idx = nms(class_boxes, class_scores, self.nms_threshold)
                if len(keep_idx) > max_per_class:
                    keep_idx = keep_idx[:max_per_class]

                final_boxes.append(class_boxes[keep_idx])
                final_labels.append(torch.full((len(keep_idx),), class_id, dtype=torch.long))
                final_scores.append(class_scores[keep_idx])

            if len(final_boxes) > 0:
                final_boxes = torch.cat(final_boxes, dim=0)
                final_labels = torch.cat(final_labels, dim=0)
                final_scores = torch.cat(final_scores, dim=0)
            else:
                final_boxes = torch.zeros((0, 4))
                final_labels = torch.zeros((0,), dtype=torch.long)
                final_scores = torch.zeros((0,))

            return {
                'boxes': final_boxes.cpu(),
                'labels': final_labels.cpu(),
                'scores': final_scores.cpu()
            }

    def prepare_support_set(self, dataset, class_names, k_shot=5, device='cpu'):
        """Compute class prototypes from the episodic support set."""
        self.model.eval()

        support_images = []
        support_boxes = []
        support_labels = []
        class_to_idx = dataset.class_to_idx
        max_boxes = 30

        import random
        limited_class_names = class_names[:getattr(__import__('config'), 'TOP_K_CLASSES', len(class_names))]
        for cls_name in limited_class_names:
            cls_idx = class_to_idx[cls_name]
            available = dataset.class_to_images[cls_name]
            if len(available) == 0:
                continue
            sampled = random.sample(available, min(k_shot, len(available)))

            for idx in sampled:
                data = dataset[idx]
                mask = (data['labels'] == cls_idx)
                if mask.sum() == 0:
                    continue

                boxes = data['boxes'][mask]
                labels = data['labels'][mask]

                if len(boxes) > max_boxes:
                    chosen = torch.randperm(len(boxes))[:max_boxes]
                    boxes = boxes[chosen]
                    labels = labels[chosen]

                support_images.append(data['image'])
                support_boxes.append(boxes)
                support_labels.append(labels)

        if len(support_images) == 0:
            raise ValueError("No support examples found for requested classes")

        images_tensor = torch.stack(support_images).to(device)
        boxes_device = [b.to(device) for b in support_boxes]

        import config as cfg
        use_amp = getattr(cfg, 'USE_AMP', False) and device == 'cuda'

        with torch.no_grad():
            embeddings = self.model.feature_extractor.extract_embeddings_chunked(
                images_tensor,
                boxes_device,
                chunk_size_frozen=getattr(cfg, 'FEATURE_CHUNK_SIZE_FROZEN', 4),
                chunk_size_unfrozen=getattr(cfg, 'FEATURE_CHUNK_SIZE_UNFROZEN', 2),
                use_amp=use_amp
            )

            labels_flat = torch.cat(support_labels).to(device)
            n_classes = len(class_names[:getattr(cfg, 'TOP_K_CLASSES', len(class_names))])
            prototypes = self.model.compute_prototypes(embeddings, labels_flat, n_classes)

        return {
            'images': images_tensor.cpu(),
            'boxes': support_boxes,
            'labels': support_labels,
            'prototypes': prototypes.cpu(),
            'class_names': limited_class_names
        }

