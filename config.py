"""Configuration for Few-Shot Object Detection"""

# Dataset Configuration
IMAGES_DIR = "dataset/images"
LABELS_DIR = "dataset/labels"
IMAGE_SIZE = 416  # Compromise
TOP_K_CLASSES = 5

# Training Configuration
N_WAY = 5  # Number of classes per episode
K_SHOT = 20  # Smaller for memory (partial unfreeze)
N_QUERY = 30  # Smaller for memory (partial unfreeze)
TRAIN_EPISODES = 10  # More episodes
VAL_EPISODES = 5  # Validation episodes  
EPOCHS = 20  # More epochs for better performance
FEATURE_CHUNK_SIZE = 4  # Split batches to avoid OOM when extracting features
FEATURE_CHUNK_SIZE_FROZEN = 4  # Split batches while backbone frozen
FEATURE_CHUNK_SIZE_UNFROZEN = 2  # Minimum 2 for BatchNorm after unfreezing
USE_AMP = True  # Enable mixed precision on CUDA

# Model Configuration
EMBEDDING_DIM = 128  # Reduced from 256 to save memory
PRETRAINED = True
USE_BACKGROUND_CLASS = True  # Enable background class for better filtering
UNFREEZE_BACKBONE_AFTER_EPOCH = 5  # Unfreeze backbone after this epoch

# Optimization Configuration
LEARNING_RATE = 0.001
LR_STEP_SIZE = 15
LR_GAMMA = 0.5

# Detection Configuration
CONF_THRESHOLD = 0.5   # Higher confidence threshold with background class
NMS_THRESHOLD = 0.4    # NMS threshold (stricter)
MAX_PROPOSALS = 300   # Limit RPN proposals per image
IOU_THRESHOLD = 0.25   # Use AP@0.25 instead of 0.5
TEMPERATURE = 0.1      # Lower temperature for sharper predictions
BACKGROUND_THRESHOLD = 0.3  # Cosine similarity threshold for background
MIN_OBJECTNESS_SCORE = 0.0  # Not used with RPN-based detector

# Proposal Configuration
PROPOSAL_SCALES = None  # RPN handles scales
PROPOSAL_ASPECTS = None
PROPOSAL_STRIDE = None

# Evaluation Configuration
NUM_TEST_IMAGES = 200  # Number of test images for evaluation
NUM_VISUALIZE = 20  # Number of samples to visualize

# Output Configuration
OUTPUT_DIR = "checkpoints"
VIZ_DIR = "visualizations"

# Device Configuration
DEVICE = "cuda"  # Will auto-fallback to CPU if CUDA unavailable

# Memory Optimization
CLEAR_CACHE = True  # Clear CUDA cache between operations
GRADIENT_CHECKPOINTING = False  # Enable if still running out of memory

