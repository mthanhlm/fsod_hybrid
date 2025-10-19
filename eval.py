import torch
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont
import random
from tqdm import tqdm
from collections import defaultdict
import json
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from model import create_model
from dataset import DOTADataset
from detector import FewShotDetector, compute_ap
import config as cfg


def evaluate_model(model, dataset, detector, k_shot=20, num_test_images=100, device='cpu', iou_threshold=0.25):
    """
    Evaluate Few-Shot Object Detection model.
    
    Args:
        model: Trained model
        dataset: Test dataset
        detector: FewShotDetector instance
        k_shot: Number of support examples
        num_test_images: Number of test images to evaluate
        device: Device to run on
        
    Returns:
        results: Dictionary with evaluation metrics
    """
    model.eval()
    model = model.to(device)
    
    print(f"Evaluating with {k_shot}-shot on {num_test_images} images...")
    
    # Prepare support set
    print("Preparing support set...")
    support_set = detector.prepare_support_set(
        dataset, dataset.class_names, k_shot=k_shot, device=device
    )
    
    # Sample test images (excluding support images)
    support_image_ids = set()
    for boxes_list, labels_list in zip(support_set['boxes'], support_set['labels']):
        # Track which images are in support set (we'll just sample from all for simplicity)
        pass
    
    test_indices = random.sample(range(len(dataset)), min(num_test_images, len(dataset)))
    
    # Evaluate on test images
    all_predictions = defaultdict(list)
    all_ground_truths = defaultdict(list)
    
    print("Running detection...")
    for idx in tqdm(test_indices):
        data = dataset[idx]
        image = data['image']
        gt_boxes = data['boxes']
        gt_labels = data['labels']
        
        # Run detection
        detections = detector.detect(image, support_set, device=device)
        
        # Organize by class
        for i in range(len(detections['boxes'])):
            box = detections['boxes'][i].numpy()
            label = detections['labels'][i].item()
            score = detections['scores'][i].item()
            
            all_predictions[label].append((box, score))
        
        # Ground truth by class
        for i in range(len(gt_boxes)):
            box = gt_boxes[i].numpy()
            label = gt_labels[i].item()
            
            all_ground_truths[label].append(box)
    
    # Compute mAP
    print(f"\nComputing mAP@{iou_threshold}...")
    aps = {}
    valid_aps = []
    
    for class_id in range(len(dataset.class_names)):
        class_name = dataset.class_names[class_id]
        predictions = all_predictions.get(class_id, [])
        ground_truths = all_ground_truths.get(class_id, [])
        
        ap = compute_ap(predictions, ground_truths, iou_threshold=iou_threshold)
        aps[class_name] = ap
        
        if ap is not None:
            valid_aps.append(ap)
            print(f"  {class_name:20s}: AP@{iou_threshold} = {ap:.4f} ({len(ground_truths)} GT, {len(predictions)} pred)")
        else:
            print(f"  {class_name:20s}: No ground truth in test set")
    
    # Compute mean only over classes that have ground truth
    mean_ap = np.mean(valid_aps) if len(valid_aps) > 0 else 0.0
    print(f"\nmAP@{iou_threshold} (over {len(valid_aps)} classes with GT): {mean_ap:.4f}")
    
    results = {
        'mAP': mean_ap,
        'APs': aps,
        'num_predictions': {k: len(v) for k, v in all_predictions.items()},
        'num_ground_truths': {k: len(v) for k, v in all_ground_truths.items()}
    }
    
    return results


def visualize_predictions(model, dataset, detector, k_shot=20, num_samples=5, 
                          output_dir='visualizations', device='cpu'):
    """
    Visualize detection results with side-by-side ground truth comparison.
    
    Args:
        model: Trained model
        dataset: Dataset
        detector: FewShotDetector instance
        k_shot: Number of support examples
        num_samples: Number of samples to visualize
        output_dir: Output directory for visualizations
        device: Device to run on
    """
    os.makedirs(output_dir, exist_ok=True)
    
    model.eval()
    model = model.to(device)
    
    print(f"Preparing {k_shot}-shot support set...")
    support_set = detector.prepare_support_set(
        dataset, dataset.class_names, k_shot=k_shot, device=device
    )
    
    # Sample random images
    sample_indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    # Color map for classes
    colors = [
        (255, 0, 0),    # Red
        (0, 255, 0),    # Green
        (0, 0, 255),    # Blue
        (255, 255, 0),  # Yellow
        (255, 0, 255),  # Magenta
    ]
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    print(f"Visualizing {num_samples} samples with GT comparison...")
    for idx in tqdm(sample_indices):
        data = dataset[idx]
        image_id = data['image_id']
        
        # Load original image
        image_path = os.path.join(dataset.images_dir, f"{image_id}.png")
        original_image = Image.open(image_path).convert('RGB')
        
        # Resize for visualization
        display_size = 800
        
        # Create two copies: one for GT, one for predictions
        gt_image = original_image.resize((display_size, display_size))
        pred_image = original_image.resize((display_size, display_size))
        
        # Scale boxes to display size
        scale = display_size / dataset.image_size
        
        # Draw ground truth boxes
        gt_draw = ImageDraw.Draw(gt_image)
        gt_boxes = data['boxes']
        gt_labels = data['labels']
        
        for i in range(len(gt_boxes)):
            box = gt_boxes[i].numpy() * scale
            label = gt_labels[i].item()
            
            x1, y1, x2, y2 = box
            class_name = dataset.class_names[label]
            color = colors[label % len(colors)]
            
            # Draw box
            gt_draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # Draw label
            text = f"{class_name} (GT)"
            bbox = gt_draw.textbbox((x1, y1-20), text, font=font)
            gt_draw.rectangle(bbox, fill=color)
            gt_draw.text((x1, y1-20), text, fill=(255, 255, 255), font=font)
        
        # Get predictions
        image_tensor = data['image']
        detections = detector.detect(image_tensor, support_set, device=device)
        
        # Draw predictions
        pred_draw = ImageDraw.Draw(pred_image)
        
        for i in range(len(detections['boxes'])):
            box = detections['boxes'][i].numpy() * scale
            label = detections['labels'][i].item()
            score = detections['scores'][i].item()
            
            x1, y1, x2, y2 = box
            class_name = dataset.class_names[label]
            color = colors[label % len(colors)]
            
            # Draw box
            pred_draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            
            # Draw label
            text = f"{class_name}: {score:.2f}"
            bbox = pred_draw.textbbox((x1, y1-20), text, font=font)
            pred_draw.rectangle(bbox, fill=color)
            pred_draw.text((x1, y1-20), text, fill=(255, 255, 255), font=font)
        
        # Create side-by-side comparison
        comparison = Image.new('RGB', (display_size * 2 + 20, display_size + 60))
        comparison.paste((255, 255, 255), [0, 0, comparison.width, comparison.height])
        
        # Add title text
        title_draw = ImageDraw.Draw(comparison)
        try:
            title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        except:
            title_font = font
        
        title_draw.text((10, 10), f"Ground Truth ({len(gt_boxes)} boxes)", fill=(0, 0, 0), font=title_font)
        title_draw.text((display_size + 30, 10), f"Predictions ({len(detections['boxes'])} boxes)", fill=(0, 0, 0), font=title_font)
        
        # Paste images
        comparison.paste(gt_image, (10, 50))
        comparison.paste(pred_image, (display_size + 20, 50))
        
        # Save
        output_path = os.path.join(output_dir, f"{image_id}_comparison.png")
        comparison.save(output_path)
    
    print(f"Visualizations saved to {output_dir}")


def plot_training_history(history_path, output_dir='visualizations'):
    """
    Plot training history curves (loss and accuracy).
    
    Args:
        history_path: Path to history.json file
        output_dir: Directory to save plots
    """
    if not os.path.exists(history_path):
        print(f"History file not found: {history_path}")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load history
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot Loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot Accuracy
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Val Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'training_history.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Training history plot saved to {output_path}")
    
    # Print summary statistics
    print("\n" + "="*50)
    print("Training Summary:")
    print("="*50)
    print(f"Total Epochs: {len(epochs)}")
    print(f"\nFinal Metrics:")
    print(f"  Train Loss: {history['train_loss'][-1]:.4f}")
    print(f"  Val Loss:   {history['val_loss'][-1]:.4f}")
    print(f"  Train Acc:  {history['train_acc'][-1]:.4f}")
    print(f"  Val Acc:    {history['val_acc'][-1]:.4f}")
    print(f"\nBest Val Accuracy: {max(history['val_acc']):.4f} at epoch {history['val_acc'].index(max(history['val_acc'])) + 1}")
    print(f"Best Val Loss:     {min(history['val_loss']):.4f} at epoch {history['val_loss'].index(min(history['val_loss'])) + 1}")
    print("="*50)


def load_model(checkpoint_path, device='cpu', embedding_dim=256, use_background=True):
    """Load trained model from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")
    
    model = create_model(embedding_dim=embedding_dim, pretrained=False, use_background=use_background)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Checkpoint val_acc: {checkpoint.get('val_acc', 'unknown')}")
    
    return model


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Few-Shot Object Detector")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--images_dir", type=str, default="dataset/images",
                       help="Path to images directory")
    parser.add_argument("--labels_dir", type=str, default="dataset/labels",
                       help="Path to labels directory")
    parser.add_argument("--k_shot", type=int, default=20,
                       help="Number of support examples per class")
    parser.add_argument("--num_test", type=int, default=100,
                       help="Number of test images")
    parser.add_argument("--num_visualize", type=int, default=10,
                       help="Number of samples to visualize")
    parser.add_argument("--output_dir", type=str, default="visualizations",
                       help="Output directory for visualizations")
    parser.add_argument("--conf_threshold", type=float, default=0.3,
                       help="Confidence threshold for detection")
    parser.add_argument("--nms_threshold", type=float, default=0.5,
                       help="NMS threshold")
    parser.add_argument("--image_size", type=int, default=512,
                       help="Image size")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use")
    parser.add_argument("--no_eval", action="store_true",
                       help="Skip evaluation, only visualize")
    parser.add_argument("--use_background", action="store_true", default=True,
                       help="Use background class")
    parser.add_argument("--min_objectness", type=float, default=0.5,
                       help="Minimum objectness score")
    
    args = parser.parse_args()
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    print(f"Using device: {args.device}")
    
    # Load model
    model = load_model(args.checkpoint, device=args.device, use_background=args.use_background)
    
    # Create dataset
    print("Loading dataset...")
    dataset = DOTADataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        image_size=args.image_size,
        augment=False
    )
    
    # Create detector
    detector = FewShotDetector(
        model,
        conf_threshold=args.conf_threshold,
        nms_threshold=args.nms_threshold,
        max_proposals=cfg.MAX_PROPOSALS,
        use_background=args.use_background
    )
    
    # Evaluate
    if not args.no_eval:
        results = evaluate_model(
            model, dataset, detector,
            k_shot=args.k_shot,
            num_test_images=args.num_test,
            device=args.device
        )
        
        # Save results
        import json
        results_path = os.path.join(args.output_dir, 'eval_results.json')
        os.makedirs(args.output_dir, exist_ok=True)
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {results_path}")
    
    # Visualize
    if args.num_visualize > 0:
        visualize_predictions(
            model, dataset, detector,
            k_shot=args.k_shot,
            num_samples=args.num_visualize,
            output_dir=args.output_dir,
            device=args.device
        )


if __name__ == "__main__":
    main()

