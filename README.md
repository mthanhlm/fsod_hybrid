# Few-Shot Object Detection for Aerial Images

This repository implements a hybrid meta-learning + transfer learning pipeline for few-shot object detection (FSOD) on aerial imagery. It couples episodic prototypical learning with a Faster R-CNN ResNet50-FPN backbone, supports mixed-precision training, and offers utilities for evaluation and visualization.

---
## 1. Dataset Preparation
This project expects the [DOTA](https://captain-whu.github.io/DOTA/dataset.html) format (or any dataset converted to the same structure).

```
fsod_hybrid/
├── dataset/
│   ├── images/    # PNG/JPG aerial tiles (e.g., P0000.png)
│   └── labels/    # Matching TXT annotations in DOTA format
│       ├── P0000.txt
│       └── ...
```

Each DOTA label must contain the 8-point oriented box polygon followed by a class name. Only the top `cfg.TOP_K_CLASSES` (default 5) are used; others are dropped automatically.


---
## 2. Installation
We rely on [uv](https://github.com/astral-sh/uv) for environment and package management.

1. **Install uv** (if you haven’t already):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Install dependencies** (creates `.venv/` automatically):
   ```bash
   git clone 
   uv sync
   ```

3. **Activate environment** (optional, uv handles this implicitly):
   ```bash
   source .venv/bin/activate
   ```

All Python commands in this README use `uv run ...` so you can skip manual activation if preferred.

---
## 3. Configuration
Main settings live in `config.py`. Key knobs:

| Section | Key Options | Default |
|---------|-------------|---------|
| Dataset | `IMAGE_SIZE`, `TOP_K_CLASSES` | 416, 5 |
| Training | `N_WAY`, `K_SHOT`, `N_QUERY`, `EPOCHS` | 5, 20, 30, 20 |
| Transfer | `UNFREEZE_BACKBONE_AFTER_EPOCH`, `PRETRAINED` | 5, `True` |
| Memory | `FEATURE_CHUNK_SIZE_*`, `USE_AMP`, `CLEAR_CACHE` | 4/4/2, `True`, `True` |
| Detection | `CONF_THRESHOLD`, `NMS_THRESHOLD`, `MAX_PROPOSALS` | 0.5, 0.4, 300 |

> **Partial unfreezing:** After the 5 epochs freeze weight training (Stage 1), only ResNet `layer4` and the ROI `box_head` are unfrozen.

---
## 4. Training
Run the full training pipeline (episodic meta-learning + evaluation) with:
```bash
uv run python main.py
```

Output artifacts:
- `checkpoints/best_model.pth` – highest validation accuracy
- `checkpoints/latest_model.pth` – most recent epoch
- `checkpoints/history.json` – tracked losses/accuracies for plotting

> **OOM tips:** If you still hit VRAM limits, try reducing `K_SHOT`/`N_QUERY`, lowering `IMAGE_SIZE`, or setting `FEATURE_CHUNK_SIZE_UNFROZEN = 2` → `4` (with BatchNorm considerations) while keeping AMP on.

---
## 5. Evaluation & Visualization
### 5.1 Quantitative Evaluation
Run evaluation on held-out queries:
```bash
uv run python eval.py --mode evaluate
```
Results are saved to `visualizations/eval_results.json`. Example snapshot:
```json
{
  "mAP": 0.1352,
  "APs": {
    "small-vehicle": 0.0515,
    "ship": 0.0024,
    "large-vehicle": 0.0873,
    "plane": 0.2390,
    "harbor": 0.2959
  }
}
```

### 5.2 Training Results & Analysis


The training progressed through two distinct phases across 20 epochs with 5-way 20-shot learning:

**Phase 1: Frozen Backbone (Epochs 1-5)**
```
Epoch 1/20 — Train Loss: 1.8638, Train Acc: 0.3693 | Val Loss: 1.0686, Val Acc: 0.6502
Epoch 2/20 — Train Loss: 1.5732, Train Acc: 0.4329 | Val Loss: 1.0206, Val Acc: 0.6476
Epoch 3/20 — Train Loss: 1.4834, Train Acc: 0.4458 | Val Loss: 1.3555, Val Acc: 0.5590
Epoch 4/20 — Train Loss: 1.3947, Train Acc: 0.4756 | Val Loss: 1.1448, Val Acc: 0.6414
Epoch 5/20 — Train Loss: 1.3649, Train Acc: 0.4837 | Val Loss: 1.0832, Val Acc: 0.6295
```

**Phase 2: Unfrozen Backbone (Epochs 6-20)**
After unfreezing layer4 and box_head with differential learning rates (0.00005 for backbone, 0.001 for projection head):
```
Epoch 6/20  — Train Loss: 1.5237, Train Acc: 0.4243 | Val Loss: 0.8432, Val Acc: 0.7371 ⭐
Epoch 7/20  — Train Loss: 1.2968, Train Acc: 0.5152 | Val Loss: 0.7290, Val Acc: 0.7975 ⭐
Epoch 8/20  — Train Loss: 1.1700, Train Acc: 0.5658 | Val Loss: 0.5320, Val Acc: 0.8702 ⭐
Epoch 9/20  — Train Loss: 1.0758, Train Acc: 0.5955 | Val Loss: 0.4789, Val Acc: 0.8811 ⭐
Epoch 10/20 — Train Loss: 1.0239, Train Acc: 0.6167 | Val Loss: 0.4950, Val Acc: 0.8663
Epoch 11/20 — Train Loss: 0.9561, Train Acc: 0.6359 | Val Loss: 0.4636, Val Acc: 0.8433
Epoch 12/20 — Train Loss: 0.9291, Train Acc: 0.6445 | Val Loss: 0.4122, Val Acc: 0.8887 ⭐
Epoch 13/20 — Train Loss: 0.8849, Train Acc: 0.6602 | Val Loss: 0.3853, Val Acc: 0.9239 ⭐ [BEST]
Epoch 14/20 — Train Loss: 0.8457, Train Acc: 0.6742 | Val Loss: 0.4082, Val Acc: 0.8453
Epoch 15/20 — Train Loss: 0.8608, Train Acc: 0.6724 | Val Loss: 0.4270, Val Acc: 0.8510
```

After learning rate reduction to 0.000025:
```
Epoch 16/20 — Train Loss: 0.8154, Train Acc: 0.6863 | Val Loss: 0.3619, Val Acc: 0.9144
Epoch 17/20 — Train Loss: 0.7776, Train Acc: 0.6979 | Val Loss: 0.4109, Val Acc: 0.8314
Epoch 18/20 — Train Loss: 0.7577, Train Acc: 0.7073 | Val Loss: 0.3151, Val Acc: 0.9212 [Lowest Loss]
Epoch 19/20 — Train Loss: 0.7746, Train Acc: 0.7009 | Val Loss: 0.4367, Val Acc: 0.8235
Epoch 20/20 — Train Loss: 0.7523, Train Acc: 0.7092 | Val Loss: 0.3862, Val Acc: 0.8618
```

#### Final Evaluation Results

**Overall Performance:**
- **mAP@0.25: 0.2014** on 200 held-out test images
- Best checkpoint from epoch 13 (val_acc: 0.9239)

**Per-Class Average Precision @0.25:**

| Class | AP@0.25 | GT Boxes | Predictions | Performance |
|-------|---------|----------|-------------|-------------|
| **harbor** | **0.3217** | 1,170 | 552 |  Best |
| **plane** | **0.3163** | 718 | 454 | Excellent |
| **large-vehicle** | **0.2767** | 1,710 | 1,027 | Good |
| **small-vehicle** | 0.0858 | 14,578 | 7,890 | Challenging |
| **ship** | 0.0066 | 6,680 | 71 | Poor |

#### Performance Analysis

**Strong Classes (AP > 0.27):**
- **Harbor & Plane**: Distinctive shapes, larger size, high contrast with surroundings
- **Large-vehicle**: Sufficient size and textural features for robust detection

**Challenging Classes:**
- **Small-vehicle (AP: 0.0858)**: Most numerous class (14,578 GT boxes) but smallest object size. The model struggles with extreme scale variation and high density. Interestingly, it generated 7,890 predictions, showing localization capability but weak classification confidence
- **Ship (AP: 0.0066)**: Severely under-predicted (only 71 predictions for 6,680 GT boxes). Likely causes:
  - Confusion with harbor structures in port areas
  - Water background may create feature ambiguity
  - Class imbalance: only 171 training images vs 393 for small-vehicle

**Meta-Learning Insights:**
- Validation accuracy exceeding training accuracy (especially after epoch 6) demonstrates the strength of episodic training
- Each validation episode samples fresh query compositions, testing true few-shot generalization
- The model learned "how to compare" objects rather than memorizing class-specific features
- This behavior is exactly what we want: prototypes that generalize to novel distributions

**Resource Efficiency:**
- Despite conservative settings (10 episodes/epoch, 20 epochs), achieved strong convergence
- Training completed in ~1.5 hours on single GPU (each epoch ~5-6 minutes)
- Mixed-precision training (AMP) enabled processing of 416×416 images with 20-shot support sets

> **Practical Takeaway:** The hybrid approach successfully combines transfer learning for localization with meta-learning for classification. Performance is bounded primarily by class characteristics (size, distinctiveness) rather than few-shot learning capability. Classes with sufficient size and distinctive features achieve 0.27-0.32 AP@0.25, competitive with few-shot detection benchmarks.

### 5.3 Training History Plot
Automatically generated after training:

![Training history](visualizations/training_history.png)

This plot shows train/val loss & accuracy across epochs (sourced from `history.json`).

### 5.4 Qualitative Visualizations
The evaluator creates side-by-side comparisons of ground truth vs. predictions:

![Prediction P0008](visualizations/P0008_comparison.png)
![Prediction P0099](visualizations/P0099_comparison.png)
![Prediction P0630](visualizations/P0630_comparison.png)

Each image illustrates the original aerial tile with GT boxes (left) and detections with confidence scores (right).

---
## 6. References
- [Faster R-CNN](https://arxiv.org/abs/1506.01497) with FPN features from `torchvision`
- [Prototypical Networks](https://arxiv.org/abs/1703.05175) for few-shot metric learning
- [DOTA: A Large-scale Dataset for Object Detection in Aerial Images](https://captain-whu.github.io/DOTA/dataset.html)

---
Happy experimenting! For questions or improvements, feel free to open an issue or contact me through my email: lammth02@gmail.com
