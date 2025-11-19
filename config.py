"""
Configuration file for ResNet-50 + T2T-ViT Hybrid Model for Facial Emotion Recognition
"""
import os
from pathlib import Path

class Config:
    # Project paths
    PROJECT_ROOT = Path(__file__).parent
    DATA_ROOT = PROJECT_ROOT / "data"
    CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
    LOG_DIR = PROJECT_ROOT / "logs"
    RESULTS_DIR = PROJECT_ROOT / "results"
    
    # Dataset paths
    RAF_DB_PATH = DATA_ROOT / "RAF-DB"
    FER_PLUS_PATH = DATA_ROOT / "FER+"
    AFFECTNET_PATH = DATA_ROOT / "AffectNet"
    CK_PLUS_PATH = DATA_ROOT / "CK+"
    EMOTIC_PATH = DATA_ROOT / "EMOTIC"
    
    # Folder-based dataset path (for simple folder structure with images)
    # Use this if you have images organized in folders without CSV files
    FOLDER_BASED_PATH = DATA_ROOT / "MyDataset"  # Change to your dataset folder name
    
    # Dataset selection strategy
    # Based on your actual dataset structure:
    # - FER+ has train/validation/test with emotion folders (largest dataset) -> Training
    # - RAF-DB has DATASET/train/test with CSV labels (high quality) -> Fine-tuning
    # - AffectNet has Train/Test with emotion folders -> Additional training/testing
    # - CK+ has angry/not_angry folders -> Benchmark (as requested)
    TRAIN_DATASET = "FER+"  # FER+ for training (largest dataset with train/val/test splits)
    FINETUNE_DATASET = "RAF-DB"  # RAF-DB for fine-tuning (high quality, well-annotated)
    TEST_DATASET = "FER+"  # Use FER+ test set for evaluation
    BENCHMARK_DATASET = "CK+"  # CK+ for benchmark (as requested)
    
    # Image preprocessing
    IMAGE_SIZE = 224
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    # Face detection
    FACE_DETECTOR = "MTCNN"  # Options: "MTCNN" or "Dlib"
    MTCNN_MIN_FACE_SIZE = 40
    MTCNN_THRESHOLDS = [0.6, 0.7, 0.7]
    MTCNN_FACTOR = 0.709
    
    # Model architecture
    RESNET_DEPTH = 50
    T2T_IMAGE_SIZE = 7  # 7x7 patches after ResNet feature extraction
    T2T_TOKEN_DIM = 2048  # ResNet-50 output dimension
    T2T_EMBED_DIM = 512
    T2T_DEPTH = 6
    T2T_NUM_HEADS = 8
    T2T_MLP_RATIO = 4.0
    T2T_DROP_RATE = 0.1
    NUM_CLASSES = 2  # Binary: not angry (0), angry (1)
    
    # Training hyperparameters
    BATCH_SIZE = 32
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    MOMENTUM = 0.9
    
    # Fine-tuning hyperparameters
    FINETUNE_EPOCHS = 20
    FINETUNE_LEARNING_RATE = 5e-5
    
    # Data split
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    # Data augmentation
    AUGMENTATION = {
        'horizontal_flip': 0.5,
        'rotation_range': 15,
        'brightness_range': 0.2,
        'contrast_range': 0.2,
        'random_crop': True,
        'crop_scale': (0.8, 1.0)
    }
    
    # Training settings
    NUM_WORKERS = 4
    PIN_MEMORY = True
    DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    
    # Checkpointing
    SAVE_EVERY_N_EPOCHS = 5
    EARLY_STOPPING_PATIENCE = 10
    
    # Emotion label mapping (binary: 0 = not angry, 1 = angry)
    EMOTION_MAPPING = {
        # RAF-DB: 7 basic emotions -> binary
        'RAF-DB': {
            'Surprise': 0, 'Fear': 0, 'Disgust': 0, 'Happiness': 0,
            'Sadness': 0, 'Neutral': 0, 'Anger': 1
        },
        # FER+: 8 emotions -> binary
        'FERPlus': {
            'neutral': 0, 'happiness': 0, 'surprise': 0, 'sadness': 0,
            'anger': 1, 'disgust': 0, 'fear': 0, 'contempt': 0
        },
        # AffectNet: 8 emotions -> binary
        'AffectNet': {
            'neutral': 0, 'happiness': 0, 'surprise': 0, 'sadness': 0,
            'anger': 1, 'disgust': 0, 'fear': 0, 'contempt': 0
        },
        # CK+: 7 emotions -> binary
        'CK+': {
            'neutral': 0, 'anger': 1, 'contempt': 0, 'disgust': 0,
            'fear': 0, 'happiness': 0, 'sadness': 0, 'surprise': 0
        },
        # EMOTIC: continuous -> binary (threshold-based)
        'EMOTIC': {
            'threshold': 0.5  # Anger score >= 0.5 -> 1, else 0
        }
    }
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        cls.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        cls.LOG_DIR.mkdir(parents=True, exist_ok=True)
        cls.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        cls.DATA_ROOT.mkdir(parents=True, exist_ok=True)

