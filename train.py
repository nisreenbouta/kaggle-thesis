"""
Training script for ResNet-50 + T2T-ViT Hybrid Model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import os
from pathlib import Path

from config import Config
from models.hybrid_model import create_model
from utils.data_utils import EmotionDataset
from utils.transforms import get_train_transforms, get_val_transforms
from utils.face_detection import FaceDetector


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} [Train]")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def train(config, dataset_name, finetune=False):
    """Main training function"""
    # Create directories
    Config.create_directories()
    
    # Device
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Face detector
    face_detector = FaceDetector(method=config.FACE_DETECTOR, device=device)
    
    # Data transforms
    train_transform = get_train_transforms(config)
    val_transform = get_val_transforms(config)
    
    # Datasets
    train_dataset = EmotionDataset(
        dataset_name=dataset_name,
        split="train",
        transform=train_transform,
        face_detector=face_detector
    )
    val_dataset = EmotionDataset(
        dataset_name=dataset_name,
        split="val",
        transform=val_transform,
        face_detector=face_detector
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    
    # Model
    model = create_model(config)
    model = model.to(device)
    
    # If finetuning, load pretrained weights
    if finetune:
        checkpoint_path = config.CHECKPOINT_DIR / f"best_model_{config.TRAIN_DATASET}.pth"
        if checkpoint_path.exists():
            print(f"Loading pretrained model from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print(f"Warning: Pretrained model not found at {checkpoint_path}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    
    if finetune:
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.FINETUNE_LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        num_epochs = config.FINETUNE_EPOCHS
        save_name = f"finetuned_model_{dataset_name}"
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        num_epochs = config.NUM_EPOCHS
        save_name = f"best_model_{dataset_name}"
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # TensorBoard
    writer = SummaryWriter(log_dir=str(config.LOG_DIR / save_name))
    
    # Training loop
    best_val_acc = 0.0
    best_val_loss = float('inf')
    patience_counter = 0
    
    print(f"\nStarting {'fine-tuning' if finetune else 'training'}...")
    for epoch in range(num_epochs):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Logging
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Validation', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Validation', val_acc, epoch)
        writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
        
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'config': config
            }
            torch.save(
                checkpoint,
                config.CHECKPOINT_DIR / f"{save_name}.pth"
            )
            print(f"✓ Saved best model (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
        
        # Periodic checkpoint
        if (epoch + 1) % config.SAVE_EVERY_N_EPOCHS == 0:
            torch.save(
                checkpoint,
                config.CHECKPOINT_DIR / f"{save_name}_epoch_{epoch+1}.pth"
            )
    
    writer.close()
    print(f"\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%")
    
    return model


if __name__ == "__main__":
    # Initial training on FER+
    print("=" * 60)
    print("Stage 1: Training on FER+ dataset")
    print("=" * 60)
    train(Config, Config.TRAIN_DATASET, finetune=False)
    
    # Fine-tuning on RAF-DB
    print("\n" + "=" * 60)
    print("Stage 2: Fine-tuning on RAF-DB dataset")
    print("=" * 60)
    train(Config, Config.FINETUNE_DATASET, finetune=True)

