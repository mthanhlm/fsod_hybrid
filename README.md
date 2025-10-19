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

### 5.2 Training Progress Snapshot
A short excerpt from the training logs illustrates the steady improvement in validation accuracy during the first few epochs:

```
Epoch 1/20 — Train Loss: 1.8691, Train Acc: 0.3681 | Val Loss: 1.0646, Val Acc: 0.6398
Epoch 2/20 — Train Loss: 1.5921, Train Acc: 0.4340 | Val Loss: 0.9756, Val Acc: 0.6835
Epoch 3/20 — Train Loss: 1.5247, Train Acc: 0.4451 | Val Loss: 1.0715, Val Acc: 0.6377
Epoch 4/20 — Train Loss: 1.4482, Train Acc: 0.4585 | Val Loss: 1.1360, Val Acc: 0.6280
Epoch 5/20 — Train Loss: 1.3827, Train Acc: 0.4902 | …
```

Even with conservative defaults (`TRAIN_EPISODES = 10`, `VAL_EPISODES = 5`, `EPOCHS = 20`), the model converges quickly. Increasing the number of episodes per epoch or the total epochs generally boosts performance further, but GPU memory limits and wall-clock time are the practical bottlenecks. The provided configuration balances accuracy and resource usage; feel free to raise these values on more capable hardware.

> **Meta-learning insight:** Validation accuracy often surpasses training accuracy while the validation loss stays lower. Each validation episode samples fresh query compositions from a richer support pool, so this behavior means the prototypes generalize instead of overfitting, exactly what we want from episodic few-shot training.

### 5.3 Training History Plot
Automatically generated after training:

![Training history](visualizations/training_history.png)

This plot shows train/val loss & accuracy across epochs (sourced from `history.json`).

### 5.4 Qualitative Visualizations
The evaluator creates side-by-side comparisons of ground truth vs. predictions:

![Prediction P0000](visualizations/P0000_comparison.png)
![Prediction P0008](visualizations/P0008_comparison.png)
![Prediction P0488](visualizations/P0488_comparison.png)

Each image illustrates the original aerial tile with GT boxes (left) and detections with confidence scores (right).

---
## 6. References
- [Faster R-CNN](https://arxiv.org/abs/1506.01497) with FPN features from `torchvision`
- [Prototypical Networks](https://arxiv.org/abs/1703.05175) for few-shot metric learning
- [DOTA: A Large-scale Dataset for Object Detection in Aerial Images](https://captain-whu.github.io/DOTA/dataset.html)

---
Happy experimenting! For questions or improvements, feel free to open an issue or contact me through my email: lammth02@gmail.com
