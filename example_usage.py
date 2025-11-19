"""
Example usage script for the ResNet-50 + T2T-ViT model
"""
import torch
from PIL import Image
import torchvision.transforms as transforms

from config import Config
from models.hybrid_model import create_model
from utils.face_detection import FaceDetector
from utils.transforms import get_val_transforms


def predict_emotion(image_path, model_path=None, device=None):
    """
    Predict emotion (angry or not angry) from a single image
    
    Args:
        image_path: Path to the image file
        model_path: Path to the trained model checkpoint (optional)
        device: Device to run inference on (optional)
    
    Returns:
        prediction: 0 (not angry) or 1 (angry)
        confidence: Confidence score for the prediction
    """
    # Setup device
    if device is None:
        device = torch.device(Config.DEVICE if torch.cuda.is_available() else "cpu")
    
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    
    # Face detection and alignment
    face_detector = FaceDetector(method=Config.FACE_DETECTOR, device=device)
    aligned_face = face_detector.detect_and_align(image)
    
    if aligned_face is None:
        print("Warning: No face detected. Using original image.")
        aligned_face = image.resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE), Image.LANCZOS)
    
    # Apply transforms
    transform = get_val_transforms(Config)
    image_tensor = transform(aligned_face).unsqueeze(0).to(device)
    
    # Load model
    model = create_model(Config)
    model = model.to(device)
    
    # Load weights if provided
    if model_path is None:
        # Try to load finetuned model
        model_path = Config.CHECKPOINT_DIR / f"finetuned_model_{Config.FINETUNE_DATASET}.pth"
        if not model_path.exists():
            model_path = Config.CHECKPOINT_DIR / f"best_model_{Config.TRAIN_DATASET}.pth"
    
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
    else:
        print(f"Warning: Model checkpoint not found at {model_path}. Using random weights.")
        model.eval()
    
    # Inference
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = torch.max(probabilities, 1)
    
    prediction = prediction.item()
    confidence = confidence.item()
    
    emotion_label = "Angry" if prediction == 1 else "Not Angry"
    
    print(f"Prediction: {emotion_label} (confidence: {confidence*100:.2f}%)")
    
    return prediction, confidence


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python example_usage.py <image_path> [model_path]")
        print("Example: python example_usage.py data/test_image.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    predict_emotion(image_path, model_path)

