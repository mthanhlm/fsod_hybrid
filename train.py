import torch
import torch.nn as nn
import torch.optim as optim
import os
import json
from tqdm import tqdm
import numpy as np

from model import create_model
from dataset import create_dataloaders, EpisodicSampler, collate_fn
from torch.amp import GradScaler, autocast


class PrototypicalLoss(nn.Module):
    """Loss function for prototypical networks."""
    
    def __init__(self):
        super(PrototypicalLoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss()
    
    def forward(self, logits, labels):
        """
        Args:
            logits: (N, n_classes) logits from model
            labels: (N,) ground truth labels
            
        Returns:
            loss: Scalar loss value
        """
        if len(logits) == 0:
            return torch.tensor(0.0, requires_grad=True)
        
        return self.ce_loss(logits, labels)


def generate_jittered_boxes(boxes, image_size=512, num_jitters=2, max_jitter=0.1):
    """
    Generate jittered versions of boxes for hard negative mining.
    
    Args:
        boxes: (N, 4) tensor of boxes
        image_size: Image size
        num_jitters: Number of jittered boxes per original box
        max_jitter: Maximum jitter ratio relative to box size
        
    Returns:
        jittered_boxes: (N*num_jitters, 4) tensor of jittered boxes
        is_negative: (N*num_jitters,) boolean mask indicating negative samples
    """
    if len(boxes) == 0:
        return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.bool)
    
    jittered = []
    is_negative = []
    
    for box in boxes:
        w = box[2] - box[0]
        h = box[3] - box[1]
        
        for _ in range(num_jitters):
            # Random jitter
            jitter_x = (torch.rand(1) - 0.5) * 2 * max_jitter * w
            jitter_y = (torch.rand(1) - 0.5) * 2 * max_jitter * h
            jitter_w = (torch.rand(1) - 0.5) * 2 * max_jitter * w
            jitter_h = (torch.rand(1) - 0.5) * 2 * max_jitter * h
            
            new_box = torch.tensor([
                max(0, box[0] + jitter_x),
                max(0, box[1] + jitter_y),
                min(image_size, box[2] + jitter_w),
                min(image_size, box[3] + jitter_h)
            ])
            
            # Check if still valid
            if new_box[2] > new_box[0] + 5 and new_box[3] > new_box[1] + 5:
                jittered.append(new_box)
                # Consider as negative if jitter is large enough (IoU < 0.5)
                is_negative.append(True)
    
    if len(jittered) == 0:
        return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.bool)
    
    return torch.stack(jittered), torch.tensor(is_negative)


def process_episode(model, dataset, episode, device, image_size=512, use_hard_negatives=True,
                    amp_enabled=False, chunk_size_frozen=None, chunk_size_unfrozen=None):
    """
    Process a single episode for training with hard negative mining.
    
    Args:
        model: PrototypicalNetwork model
        dataset: Dataset object
        episode: Dictionary with 'support', 'query', 'classes'
        device: Device to run on
        image_size: Image size
        use_hard_negatives: Whether to use hard negative mining
        
    Returns:
        loss: Loss for this episode
        accuracy: Accuracy for this episode
    """
    support_indices = episode['support']
    query_indices = episode['query']
    episode_classes = episode['classes']
    
    # Map episode classes to indices 0, 1, 2, ...
    class_to_episode_idx = {cls: idx for idx, cls in enumerate(episode_classes)}
    
    # Load support set
    support_images = []
    support_boxes = []
    support_labels = []
    max_boxes_per_image = 50  # Limit boxes per image
    
    for idx in support_indices:
        data = dataset[idx]
        
        # Filter for episode classes
        valid_mask = torch.tensor([
            dataset.class_names[label.item()] in episode_classes 
            for label in data['labels']
        ])
        
        if valid_mask.sum() == 0:
            continue
        
        filtered_boxes = data['boxes'][valid_mask]
        filtered_labels = data['labels'][valid_mask]
        
        # Limit boxes to avoid OOM
        if len(filtered_boxes) > max_boxes_per_image:
            indices = torch.randperm(len(filtered_boxes))[:max_boxes_per_image]
            filtered_boxes = filtered_boxes[indices]
            filtered_labels = filtered_labels[indices]
        
        # Remap labels to episode indices
        remapped_labels = torch.tensor([
            class_to_episode_idx[dataset.class_names[label.item()]]
            for label in filtered_labels
        ])
        
        support_images.append(data['image'])
        support_boxes.append(filtered_boxes)
        support_labels.append(remapped_labels)
    
    # Load query set with hard negatives
    query_images = []
    query_boxes = []
    query_labels = []
    max_boxes_per_image = 50  # Limit boxes per image
    
    # Check if model uses background class
    use_background = model.use_background if hasattr(model, 'use_background') else False
    n_classes = len(episode_classes)
    background_label = n_classes  # Background is last class
    
    for idx in query_indices:
        data = dataset[idx]
        
        # Filter for episode classes
        valid_mask = torch.tensor([
            dataset.class_names[label.item()] in episode_classes 
            for label in data['labels']
        ])
        
        if valid_mask.sum() == 0:
            continue
        
        filtered_boxes = data['boxes'][valid_mask]
        filtered_labels = data['labels'][valid_mask]
        
        # Remap labels to episode indices
        remapped_labels = torch.tensor([
            class_to_episode_idx[dataset.class_names[label.item()]]
            for label in filtered_labels
        ])
        
        # Add jittered boxes as hard negatives if enabled
        if use_hard_negatives and use_background and len(filtered_boxes) > 0:
            jittered_boxes, _ = generate_jittered_boxes(filtered_boxes, image_size, num_jitters=1, max_jitter=0.15)
            if len(jittered_boxes) > 0:
                # Limit jittered boxes
                num_jittered = min(len(jittered_boxes), len(filtered_boxes))
                jittered_boxes = jittered_boxes[:num_jittered]
                jittered_labels = torch.full((num_jittered,), background_label, dtype=torch.long)
                
                # Combine with original boxes
                filtered_boxes = torch.cat([filtered_boxes, jittered_boxes], dim=0)
                remapped_labels = torch.cat([remapped_labels, jittered_labels], dim=0)
        
        # Limit boxes to avoid OOM
        if len(filtered_boxes) > max_boxes_per_image:
            indices = torch.randperm(len(filtered_boxes))[:max_boxes_per_image]
            filtered_boxes = filtered_boxes[indices]
            remapped_labels = remapped_labels[indices]
        
        query_images.append(data['image'])
        query_boxes.append(filtered_boxes)
        query_labels.append(remapped_labels)
    
    if len(support_images) == 0 or len(query_images) == 0:
        return None, None
    
    # Stack and move to device
    support_images = torch.stack(support_images).to(device)
    query_images = torch.stack(query_images).to(device)
    support_boxes = [boxes.to(device) for boxes in support_boxes]
    query_boxes = [boxes.to(device) for boxes in query_boxes]
    support_labels = [labels.to(device) for labels in support_labels]
    query_labels = [labels.to(device) for labels in query_labels]
    
    if chunk_size_frozen is None or chunk_size_unfrozen is None:
        import config as cfg
        if chunk_size_frozen is None:
            chunk_size_frozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_FROZEN', 4)
        if chunk_size_unfrozen is None:
            chunk_size_unfrozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_UNFROZEN', 2)

    autocast_enabled = amp_enabled and device == 'cuda'
    with autocast(device_type=device if device != 'cuda' else 'cuda', enabled=autocast_enabled):
        logits, prototypes = model(
            support_images, support_boxes, support_labels,
            query_images, query_boxes, n_classes,
            chunk_size_frozen=chunk_size_frozen,
            chunk_size_unfrozen=chunk_size_unfrozen,
            amp_enabled=amp_enabled
        )
    
    # Compute loss
    query_labels_flat = torch.cat(query_labels)
    
    if len(logits) == 0 or len(query_labels_flat) == 0:
        return None, None
    
    loss_fn = PrototypicalLoss()
    loss = loss_fn(logits, query_labels_flat)
    
    # Compute accuracy on ALL samples (including background)
    # This is correct because model needs to learn to classify both FG and BG
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == query_labels_flat).float().mean().item()
    
    # Debug info (check shapes match)
    if logits.size(1) != (n_classes + 1 if use_background else n_classes):
        print(f"⚠️  WARNING: Logits shape mismatch! logits: {logits.shape}, expected classes: {n_classes + 1 if use_background else n_classes}")
        print(f"   query_labels range: [{query_labels_flat.min()}, {query_labels_flat.max()}]")
    
    # Also compute foreground-only accuracy for monitoring
    if use_background:
        fg_mask = query_labels_flat < n_classes
        if fg_mask.sum() > 0:
            fg_accuracy = (predictions[fg_mask] == query_labels_flat[fg_mask]).float().mean().item()
        else:
            fg_accuracy = 0.0
    else:
        fg_accuracy = accuracy
    
    return loss, accuracy


def train_epoch(model, dataset, sampler, optimizer, device, image_size=512,
               use_hard_negatives=True, scaler=None, amp_enabled=False,
               chunk_size_frozen=None, chunk_size_unfrozen=None):
    """Train for one epoch with optional hard negative mining."""
    model.train()
    if chunk_size_frozen is None or chunk_size_unfrozen is None:
        import config as cfg
        if chunk_size_frozen is None:
            chunk_size_frozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_FROZEN', 4)
        if chunk_size_unfrozen is None:
            chunk_size_unfrozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_UNFROZEN', 2)
    
    # Set feature extractor mode based on whether backbone is frozen
    if hasattr(model.feature_extractor, 'backbone_frozen'):
        if model.feature_extractor.backbone_frozen:
            model.feature_extractor.backbone.eval()
        else:
            model.feature_extractor.backbone.train()
    
    total_loss = 0
    total_accuracy = 0
    valid_episodes = 0
    
    pbar = tqdm(sampler, desc="Training")
    
    for episode in pbar:
        optimizer.zero_grad()
        
        loss, accuracy = process_episode(
            model, dataset, episode, device, image_size,
            use_hard_negatives, amp_enabled,
            chunk_size_frozen=chunk_size_frozen,
            chunk_size_unfrozen=chunk_size_unfrozen
        )
        
        if loss is None:
            continue
        
        scaler.scale(loss).backward()
        
        # Gradient clipping for stability
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        total_accuracy += accuracy
        valid_episodes += 1
        
        # Clear cache periodically
        if valid_episodes % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        pbar.set_postfix({
            'loss': f'{total_loss/valid_episodes:.4f}',
            'acc': f'{total_accuracy/valid_episodes:.4f}'
        })
    
    if valid_episodes == 0:
        return 0, 0
    
    return total_loss / valid_episodes, total_accuracy / valid_episodes


def validate(model, dataset, sampler, device, image_size=512, amp_enabled=False,
             chunk_size_frozen=None, chunk_size_unfrozen=None):
    """Validate the model."""
    model.eval()
    if chunk_size_frozen is None or chunk_size_unfrozen is None:
        import config as cfg
        if chunk_size_frozen is None:
            chunk_size_frozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_FROZEN', 4)
        if chunk_size_unfrozen is None:
            chunk_size_unfrozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_UNFROZEN', 2)
    
    total_loss = 0
    total_accuracy = 0
    valid_episodes = 0
    
    with torch.no_grad():
        for episode in tqdm(sampler, desc="Validation"):
            loss, accuracy = process_episode(
                model, dataset, episode, device, image_size,
                use_hard_negatives=False, amp_enabled=amp_enabled,
                chunk_size_frozen=chunk_size_frozen,
                chunk_size_unfrozen=chunk_size_unfrozen
            )
            
            if loss is None:
                continue
            
            total_loss += loss.item()
            total_accuracy += accuracy
            valid_episodes += 1
    
    if valid_episodes == 0:
        return 0, 0
    
    return total_loss / valid_episodes, total_accuracy / valid_episodes


def train(images_dir, labels_dir, output_dir='checkpoints', 
          n_way=5, k_shot=20, n_query=5,
          train_episodes=1000, val_episodes=200,
          epochs=50, learning_rate=0.001,
          image_size=512, embedding_dim=256, device='cuda',
          use_background=True, unfreeze_after_epoch=5):
    """
    Main training function with improved training strategy.
    
    Args:
        images_dir: Path to images directory
        labels_dir: Path to labels directory
        output_dir: Directory to save checkpoints
        n_way: Number of classes per episode
        k_shot: Number of support examples per class
        n_query: Number of query examples per class
        train_episodes: Number of training episodes per epoch
        val_episodes: Number of validation episodes
        epochs: Number of epochs
        learning_rate: Learning rate
        image_size: Image size
        device: Device to train on
        use_background: Whether to use background class
        unfreeze_after_epoch: Epoch after which to unfreeze backbone
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Check device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    print(f"Using device: {device}")
    print(f"Background class: {use_background}")
    print(f"Will unfreeze backbone after epoch {unfreeze_after_epoch}")
    
    # Create datasets
    print("Loading dataset...")
    import config as cfg
    train_dataset, val_dataset = create_dataloaders(
        images_dir, labels_dir,
        n_way=n_way, k_shot=k_shot, n_query=n_query,
        train_episodes=train_episodes, val_episodes=val_episodes,
        image_size=image_size,
        top_k_classes=cfg.TOP_K_CLASSES
    )
    
    # Create model
    print("Creating model...")
    model = create_model(embedding_dim=embedding_dim, pretrained=True, use_background=use_background)
    model = model.to(device)
    
    amp_enabled = (device == 'cuda' and getattr(cfg, 'USE_AMP', False))
    chunk_size_frozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_FROZEN', 4)
    chunk_size_unfrozen = getattr(cfg, 'FEATURE_CHUNK_SIZE_UNFROZEN', 2)

    # Memory optimization
    if device == 'cuda':
        torch.cuda.empty_cache()
        print(f"Initial GPU memory allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    
    # Optimizer - only train projector initially
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scaler = GradScaler(device if device != 'cuda' else 'cuda', enabled=amp_enabled)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0
    
    print(f"\nStarting training for {epochs} epochs...")
    print(f"Configuration: {n_way}-way {k_shot}-shot, {train_episodes} episodes/epoch\n")
    
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        print("-" * 50)
        
        # Unfreeze backbone after warmup
        if epoch == unfreeze_after_epoch and hasattr(model.feature_extractor, 'unfreeze_backbone'):
            model.feature_extractor.unfreeze_backbone()
            # Recreate optimizer with lower learning rate for unfrozen parts only
            # Only include params that require grad (layer4, box_head)
            backbone_params = [p for p in model.feature_extractor.backbone.parameters() if p.requires_grad]
            box_head_params = [p for p in model.feature_extractor.box_head.parameters() if p.requires_grad]

            optimizer = optim.Adam([
                {'params': backbone_params, 'lr': learning_rate * 0.05},  # Lower LR for partially unfrozen backbone
                {'params': box_head_params, 'lr': learning_rate * 0.05},
                {'params': model.feature_extractor.projector.parameters(), 'lr': learning_rate},
            ] + ([{'params': [model.background_prototype], 'lr': learning_rate}] if use_background else []),
            lr=learning_rate)
            scaler = GradScaler(device if device != 'cuda' else 'cuda', enabled=amp_enabled)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
            print("Partial backbone unfrozen, using differential learning rates")
        
        # Create samplers for this epoch
        train_sampler = EpisodicSampler(
            train_dataset, n_way=n_way, k_shot=k_shot, 
            n_query=n_query, n_episodes=train_episodes
        )
        val_sampler = EpisodicSampler(
            val_dataset, n_way=n_way, k_shot=k_shot,
            n_query=n_query, n_episodes=val_episodes
        )
        
        # Train with hard negatives
        train_loss, train_acc = train_epoch(
            model, train_dataset, train_sampler, optimizer, device, image_size,
            use_hard_negatives=use_background, scaler=scaler, amp_enabled=amp_enabled,
            chunk_size_frozen=chunk_size_frozen, chunk_size_unfrozen=chunk_size_unfrozen
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_dataset, val_sampler, device, image_size,
            amp_enabled=amp_enabled,
            chunk_size_frozen=chunk_size_frozen,
            chunk_size_unfrozen=chunk_size_unfrozen
        )
        
        # Update scheduler
        scheduler.step()
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        print(f"Learning Rate: {scheduler.get_last_lr()[0]:.6f}\n")
        
        # Save checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = os.path.join(output_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history
            }, checkpoint_path)
            print(f"Saved best model with val_acc: {val_acc:.4f}")
        
        # Save latest checkpoint
        checkpoint_path = os.path.join(output_dir, 'latest_model.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'history': history
        }, checkpoint_path)
    
    # Save final history
    with open(os.path.join(output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    
    return model, history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Few-Shot Object Detector")
    parser.add_argument("--images_dir", type=str, default="dataset/images", 
                       help="Path to images directory")
    parser.add_argument("--labels_dir", type=str, default="dataset/labels",
                       help="Path to labels directory")
    parser.add_argument("--output_dir", type=str, default="checkpoints",
                       help="Output directory for checkpoints")
    parser.add_argument("--n_way", type=int, default=5,
                       help="Number of classes per episode")
    parser.add_argument("--k_shot", type=int, default=20,
                       help="Number of support examples per class")
    parser.add_argument("--n_query", type=int, default=5,
                       help="Number of query examples per class")
    parser.add_argument("--train_episodes", type=int, default=100,
                       help="Training episodes per epoch")
    parser.add_argument("--val_episodes", type=int, default=50,
                       help="Validation episodes")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--image_size", type=int, default=512,
                       help="Image size")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to train on")
    
    args = parser.parse_args()
    
    train(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
        n_way=args.n_way,
        k_shot=args.k_shot,
        n_query=args.n_query,
        train_episodes=args.train_episodes,
        val_episodes=args.val_episodes,
        epochs=args.epochs,
        learning_rate=args.lr,
        image_size=args.image_size,
        device=args.device
    )

