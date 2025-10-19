import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.image_list import ImageList


class FeatureExtractor(nn.Module):
    """Backbone + RPN feature extractor built on Faster R-CNN."""

    def __init__(self, embedding_dim=256, pretrained=True):
        super().__init__()

        weights = "DEFAULT" if pretrained else None
        detection_model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=weights)

        self.backbone = detection_model.backbone
        self.rpn = detection_model.rpn
        self.box_roi_pool = detection_model.roi_heads.box_roi_pool
        self.box_head = detection_model.roi_heads.box_head
        self.box_predictor = detection_model.roi_heads.box_predictor

        # Freeze backbone + RPN initially for meta-learner warmup
        self.backbone_frozen = True
        for module in [self.backbone, self.rpn, self.box_head]:
            for param in module.parameters():
                param.requires_grad = False

        # Representation dimension from ROI head
        if hasattr(self.box_head, "fc7"):
            self.feature_dim = self.box_head.fc7.out_features
        else:
            self.feature_dim = 1024

        # Projection head into metric space
        self.projector = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )

        self.embedding_dim = embedding_dim

    def _build_image_list(self, images):
        if isinstance(images, torch.Tensor):
            batch = images
        else:
            batch = torch.stack(images)

        image_sizes = [tuple(img.shape[-2:]) for img in batch]
        return ImageList(batch, image_sizes)

    def forward(self, images, return_proposals=False):
        """Run backbone (and optionally RPN) on a batch of images."""
        if self.backbone_frozen:
            self.backbone.eval()
            self.rpn.eval()
        else:
            self.backbone.train()
            self.rpn.train()

        image_list = self._build_image_list(images)
        features = self.backbone(image_list.tensors)
        if isinstance(features, torch.Tensor):
            features = {"0": features}

        proposals = None
        if return_proposals:
            proposals, _ = self.rpn(image_list, features)

        return features, image_list.image_sizes, proposals

    def extract_roi_features(self, features, boxes, image_sizes):
        """Pool ROI features and project into embedding space."""
        if len(boxes) == 0 or sum(b.shape[0] for b in boxes) == 0:
            return torch.zeros((0, self.embedding_dim), device=self.projector[0].weight.device)

        roi_features = self.box_roi_pool(features, boxes, image_sizes)
        if roi_features.numel() == 0:
            return torch.zeros((0, self.embedding_dim), device=self.projector[0].weight.device)

        pooled = self.box_head(roi_features)
        embeddings = self.projector(pooled)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings

    def extract_embeddings_chunked(self, images, boxes, chunk_size_frozen=4, chunk_size_unfrozen=2, use_amp=False):
        """Helper to process image batches in smaller chunks to save memory."""
        all_embeddings = []
        start = 0
        chunk_size = chunk_size_unfrozen if not self.backbone_frozen else chunk_size_frozen
        while start < images.shape[0]:
            end = min(start + chunk_size, images.shape[0])
            chunk_images = images[start:end]
            chunk_boxes = boxes[start:end]
            autocast_enabled = use_amp and chunk_images.device.type == 'cuda'
            with torch.amp.autocast(device_type=chunk_images.device.type, enabled=autocast_enabled):
                features, sizes, _ = self(chunk_images)
                features_dict = features if isinstance(features, dict) else {"0": features}
                embeddings = self.extract_roi_features(features_dict, chunk_boxes, sizes)
            all_embeddings.append(embeddings)
            start = end
        if len(all_embeddings) == 0:
            return torch.zeros((0, self.embedding_dim), device=images.device)
        return torch.cat(all_embeddings, dim=0)

    def unfreeze_backbone(self):
        """Partially unfreeze backbone (only layer4) + box_head."""
        print("Partially unfreezing backbone (only layer4) + box_head...")
        self.backbone_frozen = False

        # Unfreeze only layer4 of ResNet (highest-level features)
        if hasattr(self.backbone, 'body') and hasattr(self.backbone.body, 'layer4'):
            for param in self.backbone.body.layer4.parameters():
                param.requires_grad = True
            print("  ✓ Unfroze backbone.body.layer4")

        # Keep FPN frozen to reduce memory usage
        if hasattr(self.backbone, 'fpn'):
            for param in self.backbone.fpn.parameters():
                param.requires_grad = False
        print("  → Kept FPN frozen")

        # Keep RPN frozen to reduce memory usage
        for param in self.rpn.parameters():
            param.requires_grad = False
        print("  → Kept RPN frozen")

        # Unfreeze box_head (important for ROI features)
        for param in self.box_head.parameters():
            param.requires_grad = True
        print("  ✓ Unfroze box_head")

        # Keep layer1, layer2, layer3 frozen (low-level features don't need fine-tuning)
        print("  → Kept layer1, layer2, layer3 frozen (saves memory)")


class PrototypicalNetwork(nn.Module):
    """Prototypical Network for Few-Shot Object Detection."""
    
    def __init__(self, feature_extractor, use_background=True):
        super(PrototypicalNetwork, self).__init__()
        self.feature_extractor = feature_extractor
        self.use_background = use_background
        
        # Background prototype (learned parameter)
        if use_background:
            self.background_prototype = nn.Parameter(
                torch.randn(feature_extractor.embedding_dim)
            )
            # Initialize with small values to represent "no object"
            nn.init.normal_(self.background_prototype, mean=0, std=0.01)
        
    def compute_prototypes(self, support_embeddings, support_labels, n_classes):
        """Compute class prototypes from support embeddings."""
        prototypes = []
        for c in range(n_classes):
            mask = support_labels == c
            if mask.sum() > 0:
                class_embeddings = support_embeddings[mask]
                prototype = class_embeddings.mean(dim=0)
                prototype = F.normalize(prototype.unsqueeze(0), p=2, dim=1).squeeze(0)
                prototypes.append(prototype)
            else:
                prototypes.append(torch.zeros(support_embeddings.size(1), device=support_embeddings.device))
        
        prototypes = torch.stack(prototypes)
        
        if self.use_background:
            bg_proto = F.normalize(self.background_prototype.unsqueeze(0), p=2, dim=1).squeeze(0)
            prototypes = torch.cat([prototypes, bg_proto.unsqueeze(0)], dim=0)
        
        return prototypes
    
    def compute_distances(self, query_embeddings, prototypes):
        """Cosine similarity (negative distance) between query embeddings and prototypes."""
        similarities = torch.matmul(query_embeddings, prototypes.t())
        distances = -similarities
        return distances
    
    def forward(self, support_images, support_boxes, support_labels,
                query_images, query_boxes, n_classes,
                chunk_size_frozen=4, chunk_size_unfrozen=2, amp_enabled=False):
        """Forward pass for episodic training using Faster R-CNN features."""
        # Extract support features + proposals
        import config as cfg
        support_embeddings = self.feature_extractor.extract_embeddings_chunked(
            support_images,
            support_boxes,
            chunk_size_frozen=chunk_size_frozen,
            chunk_size_unfrozen=chunk_size_unfrozen,
            use_amp=amp_enabled and support_images.device.type == 'cuda'
        )
        support_labels_flat = torch.cat(support_labels) if len(support_labels) > 0 else torch.tensor([], dtype=torch.long)
        
        # Compute prototypes
        prototypes = self.compute_prototypes(support_embeddings, support_labels_flat, n_classes)
        
        # Extract query features using provided boxes
        query_embeddings = self.feature_extractor.extract_embeddings_chunked(
            query_images,
            query_boxes,
            chunk_size_frozen=chunk_size_frozen,
            chunk_size_unfrozen=chunk_size_unfrozen,
            use_amp=amp_enabled and query_images.device.type == 'cuda'
        )
        
        if len(query_embeddings) > 0:
            distances = self.compute_distances(query_embeddings, prototypes)
            logits = -distances / cfg.TEMPERATURE
        else:
            num_classes_with_bg = n_classes + 1 if self.use_background else n_classes
            device = support_images.device
            logits = torch.zeros((0, num_classes_with_bg), device=device)
        
        return logits, prototypes


def create_model(embedding_dim=256, pretrained=True, use_background=True):
    """Create Few-Shot Object Detection model."""
    feature_extractor = FeatureExtractor(embedding_dim=embedding_dim, pretrained=pretrained)
    model = PrototypicalNetwork(feature_extractor, use_background=use_background)
    return model

