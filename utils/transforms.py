"""
Data augmentation and transformation utilities
"""
import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
import random
import numpy as np
from PIL import Image
from config import Config


class RandomRotation:
    """Random rotation within specified range"""
    def __init__(self, degrees=15):
        self.degrees = degrees
    
    def __call__(self, img):
        angle = random.uniform(-self.degrees, self.degrees)
        return F.rotate(img, angle)


class RandomBrightness:
    """Random brightness adjustment"""
    def __init__(self, factor=0.2):
        self.factor = factor
    
    def __call__(self, img):
        factor = 1 + random.uniform(-self.factor, self.factor)
        return F.adjust_brightness(img, factor)


class RandomContrast:
    """Random contrast adjustment"""
    def __init__(self, factor=0.2):
        self.factor = factor
    
    def __call__(self, img):
        factor = 1 + random.uniform(-self.factor, self.factor)
        return F.adjust_contrast(img, factor)


class RandomCrop:
    """Random crop with scale"""
    def __init__(self, scale=(0.8, 1.0), size=224):
        self.scale = scale
        self.size = size
    
    def __call__(self, img):
        # Random scale
        scale = random.uniform(*self.scale)
        new_size = int(self.size * scale)
        
        # Random crop
        width, height = img.size
        if width < new_size or height < new_size:
            return F.resize(img, (self.size, self.size))
        
        x = random.randint(0, width - new_size)
        y = random.randint(0, height - new_size)
        
        img = F.crop(img, y, x, new_size, new_size)
        img = F.resize(img, (self.size, self.size))
        
        return img


def get_train_transforms(config):
    """Get training data augmentation transforms"""
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=config.AUGMENTATION['horizontal_flip']),
        RandomRotation(degrees=config.AUGMENTATION['rotation_range']),
        RandomBrightness(factor=config.AUGMENTATION['brightness_range']),
        RandomContrast(factor=config.AUGMENTATION['contrast_range']),
        RandomCrop(scale=config.AUGMENTATION['crop_scale'], size=config.IMAGE_SIZE) 
            if config.AUGMENTATION['random_crop'] else transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])


def get_val_transforms(config):
    """Get validation/test transforms (no augmentation)"""
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])

