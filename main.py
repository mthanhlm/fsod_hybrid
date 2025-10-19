import torch
import os
import json
import config as cfg
from train import train
from eval import load_model, evaluate_model, visualize_predictions, plot_training_history
from dataset import DOTADataset
from detector import FewShotDetector

# Set memory allocator for better CUDA memory management
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def main():
    print("=" * 70)
    print("Few-Shot Object Detection - Meta-Learning + Transfer Learning")
    print("=" * 70)
    
    # Check device
    device = cfg.DEVICE
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    print(f"\nConfiguration:")
    print(f"  Device: {device}")
    print(f"  Image size: {cfg.IMAGE_SIZE}")
    print(f"  Training: {cfg.N_WAY}-way {cfg.K_SHOT}-shot")
    print(f"  Episodes: {cfg.TRAIN_EPISODES} per epoch for {cfg.EPOCHS} epochs")
    print(f"  Learning rate: {cfg.LEARNING_RATE}")
    print(f"  Background class: {cfg.USE_BACKGROUND_CLASS}")
    print(f"  Unfreeze backbone after epoch: {cfg.UNFREEZE_BACKBONE_AFTER_EPOCH}")
    print(f"  Evaluation: {cfg.NUM_TEST_IMAGES} test images, {cfg.NUM_VISUALIZE} visualizations")
    print()
    
    # Phase 1: Training
    print("=" * 70)
    print("PHASE 1: TRAINING")
    print("=" * 70)
    
    model = train(
        images_dir=cfg.IMAGES_DIR,
        labels_dir=cfg.LABELS_DIR,
        output_dir=cfg.OUTPUT_DIR,
        n_way=cfg.N_WAY,
        k_shot=cfg.K_SHOT,
        n_query=cfg.N_QUERY,
        train_episodes=cfg.TRAIN_EPISODES,
        val_episodes=cfg.VAL_EPISODES,
        epochs=cfg.EPOCHS,
        learning_rate=cfg.LEARNING_RATE,
        image_size=cfg.IMAGE_SIZE,
        embedding_dim=cfg.EMBEDDING_DIM,
        device=device,
        use_background=cfg.USE_BACKGROUND_CLASS,
        unfreeze_after_epoch=cfg.UNFREEZE_BACKBONE_AFTER_EPOCH
    )
    
    # Clear CUDA cache
    if device == 'cuda' and cfg.CLEAR_CACHE:
        torch.cuda.empty_cache()
        print("\nCleared CUDA cache")
    
    # Plot training history
    print("\n" + "=" * 70)
    print("PLOTTING TRAINING HISTORY")
    print("=" * 70)
    history_path = os.path.join(cfg.OUTPUT_DIR, 'history.json')
    plot_training_history(history_path, output_dir=cfg.VIZ_DIR)
    
    # Phase 2: Evaluation
    print("\n" + "=" * 70)
    print("PHASE 2: EVALUATION")
    print("=" * 70)
    
    # Load best model
    checkpoint_path = os.path.join(cfg.OUTPUT_DIR, 'best_model.pth')
    if os.path.exists(checkpoint_path):
        print(f"\nLoading best model from {checkpoint_path}")
        model = load_model(checkpoint_path, device=device, embedding_dim=cfg.EMBEDDING_DIM, 
                          use_background=cfg.USE_BACKGROUND_CLASS)
    else:
        print("\nUsing current model (no checkpoint found)")
    
    # Create dataset
    print("\nLoading dataset for evaluation...")
    dataset = DOTADataset(
        images_dir=cfg.IMAGES_DIR,
        labels_dir=cfg.LABELS_DIR,
        image_size=cfg.IMAGE_SIZE,
        augment=False
    )
    
    # Create detector
    detector = FewShotDetector(
        model,
        conf_threshold=cfg.CONF_THRESHOLD,
        nms_threshold=cfg.NMS_THRESHOLD,
        max_proposals=cfg.MAX_PROPOSALS,
        use_background=cfg.USE_BACKGROUND_CLASS
    )
    
    # Evaluate
    print(f"\nEvaluating with {cfg.K_SHOT}-shot on {cfg.NUM_TEST_IMAGES} images...")
    results = evaluate_model(
        model, dataset, detector,
        k_shot=cfg.K_SHOT,
        num_test_images=cfg.NUM_TEST_IMAGES,
        device=device,
        iou_threshold=cfg.IOU_THRESHOLD
    )
    
    # Save results
    os.makedirs(cfg.VIZ_DIR, exist_ok=True)
    results_path = os.path.join(cfg.VIZ_DIR, 'eval_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    # Clear CUDA cache
    if device == 'cuda' and cfg.CLEAR_CACHE:
        torch.cuda.empty_cache()
        print("Cleared CUDA cache")
    
    # Visualize
    print(f"\nGenerating {cfg.NUM_VISUALIZE} visualizations...")
    visualize_predictions(
        model, dataset, detector,
        k_shot=cfg.K_SHOT,
        num_samples=cfg.NUM_VISUALIZE,
        output_dir=cfg.VIZ_DIR,
        device=device
    )
    
    print("\n" + "=" * 70)
    print("COMPLETED!")
    print("=" * 70)
    print(f"\n📁 Output:")
    print(f"  Checkpoints: {cfg.OUTPUT_DIR}/")
    print(f"  Visualizations: {cfg.VIZ_DIR}/")
    print(f"  Eval results: {results_path}")
    print(f"\n📊 Performance:")
    print(f"  mAP@{cfg.IOU_THRESHOLD}: {results['mAP']:.4f}")
    print(f"  Test images: {cfg.NUM_TEST_IMAGES}")
    print(f"  Visualizations generated: {cfg.NUM_VISUALIZE}")
    
    # Print per-class AP
    print(f"\n📈 Per-Class AP@{cfg.IOU_THRESHOLD}:")
    for class_name, ap in results['APs'].items():
        print(f"  {class_name:20s}: {ap:.4f}")
    
    print("\n" + "=" * 70)
    print("✅ Training and Evaluation Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
