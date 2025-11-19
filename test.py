"""
Testing and evaluation script
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from config import Config
from models.hybrid_model import create_model
from utils.data_utils import EmotionDataset
from utils.transforms import get_val_transforms
from utils.face_detection import FaceDetector


def evaluate(model, dataloader, device, dataset_name):
    """Evaluate model and return metrics"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels
    }


def plot_confusion_matrix(cm, dataset_name, save_path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Not Angry', 'Angry'],
                yticklabels=['Not Angry', 'Angry'])
    plt.title(f'Confusion Matrix - {dataset_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def test(config, dataset_name, model_path=None):
    """Main testing function"""
    # Device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Face detector
    face_detector = FaceDetector(method=config.FACE_DETECTOR, device=device)
    
    # Data transforms
    test_transform = get_val_transforms(config)
    
    # Test dataset
    test_dataset = EmotionDataset(
        dataset_name=dataset_name,
        split="test",
        transform=test_transform,
        face_detector=face_detector
    )
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    # Model
    model = create_model(config)
    model = model.to(device)
    
    # Load model weights
    if model_path is None:
        # Try to load finetuned model first, then base model
        finetuned_path = config.CHECKPOINT_DIR / f"finetuned_model_{config.FINETUNE_DATASET}.pth"
        base_path = config.CHECKPOINT_DIR / f"best_model_{config.TRAIN_DATASET}.pth"
        
        if finetuned_path.exists():
            model_path = finetuned_path
        elif base_path.exists():
            model_path = base_path
        else:
            raise FileNotFoundError(f"No model checkpoint found. Please train the model first.")
    
    print(f"Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    print(f"\nEvaluating on {dataset_name} test set...")
    results = evaluate(model, test_loader, device, dataset_name)
    
    # Print results
    print("\n" + "=" * 60)
    print(f"Test Results - {dataset_name}")
    print("=" * 60)
    print(f"Accuracy:  {results['accuracy']*100:.2f}%")
    print(f"Precision: {results['precision']*100:.2f}%")
    print(f"Recall:    {results['recall']*100:.2f}%")
    print(f"F1-Score:  {results['f1']*100:.2f}%")
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    
    # Plot confusion matrix
    cm_path = config.RESULTS_DIR / f"confusion_matrix_{dataset_name}.png"
    plot_confusion_matrix(results['confusion_matrix'], dataset_name, cm_path)
    print(f"\nConfusion matrix saved to {cm_path}")
    
    # Save results
    results_path = config.RESULTS_DIR / f"test_results_{dataset_name}.txt"
    with open(results_path, 'w') as f:
        f.write(f"Test Results - {dataset_name}\n")
        f.write("=" * 60 + "\n")
        f.write(f"Accuracy:  {results['accuracy']*100:.2f}%\n")
        f.write(f"Precision: {results['precision']*100:.2f}%\n")
        f.write(f"Recall:    {results['recall']*100:.2f}%\n")
        f.write(f"F1-Score:  {results['f1']*100:.2f}%\n")
        f.write(f"\nConfusion Matrix:\n{results['confusion_matrix']}\n")
    
    print(f"Results saved to {results_path}")
    
    return results


def benchmark(config):
    """Benchmark model on multiple datasets"""
    print("=" * 60)
    print("Benchmarking on multiple datasets")
    print("=" * 60)
    
    # Load model
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    model = create_model(config)
    model = model.to(device)
    
    # Try to load finetuned model
    model_path = config.CHECKPOINT_DIR / f"finetuned_model_{config.FINETUNE_DATASET}.pth"
    if not model_path.exists():
        model_path = config.CHECKPOINT_DIR / f"best_model_{config.TRAIN_DATASET}.pth"
    
    if model_path.exists():
        print(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Warning: No model checkpoint found. Using random weights.")
    
    face_detector = FaceDetector(method=config.FACE_DETECTOR, device=device)
    test_transform = get_val_transforms(config)
    
    # Benchmark on each dataset
    datasets = [config.BENCHMARK_DATASET, config.TEST_DATASET]
    all_results = {}
    
    for dataset_name in datasets:
        try:
            test_dataset = EmotionDataset(
                dataset_name=dataset_name,
                split="test",
                transform=test_transform,
                face_detector=face_detector
            )
            
            if len(test_dataset) == 0:
                print(f"Skipping {dataset_name}: No test samples found")
                continue
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=config.BATCH_SIZE,
                shuffle=False,
                num_workers=config.NUM_WORKERS,
                pin_memory=config.PIN_MEMORY
            )
            
            print(f"\nEvaluating on {dataset_name}...")
            results = evaluate(model, test_loader, device, dataset_name)
            all_results[dataset_name] = results
            
            print(f"  Accuracy: {results['accuracy']*100:.2f}%")
            print(f"  F1-Score: {results['f1']*100:.2f}%")
            
        except Exception as e:
            print(f"Error evaluating on {dataset_name}: {e}")
            continue
    
    # Summary
    print("\n" + "=" * 60)
    print("Benchmark Summary")
    print("=" * 60)
    for dataset_name, results in all_results.items():
        print(f"{dataset_name}:")
        print(f"  Accuracy:  {results['accuracy']*100:.2f}%")
        print(f"  Precision: {results['precision']*100:.2f}%")
        print(f"  Recall:    {results['recall']*100:.2f}%")
        print(f"  F1-Score:  {results['f1']*100:.2f}%")
        print()
    
    return all_results


if __name__ == "__main__":
    # Test on CK+ dataset
    print("Testing on CK+ dataset...")
    test(Config, Config.TEST_DATASET)
    
    # Benchmark on multiple datasets
    print("\n")
    benchmark(Config)

