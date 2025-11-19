"""
Data utilities for emotion recognition datasets
"""
import os
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
import torch
from config import Config


class EmotionDataset(Dataset):
    """Unified dataset class for emotion recognition"""
    def __init__(
        self,
        dataset_name,
        split="train",
        transform=None,
        face_detector=None,
        data_dir=None
    ):
        self.dataset_name = dataset_name
        self.split = split
        self.transform = transform
        self.face_detector = face_detector
        
        # Get data directory
        if data_dir is not None:
            self.data_dir = data_dir
        elif dataset_name in ["FolderBased", "Simple"]:
            self.data_dir = Config.FOLDER_BASED_PATH
        else:
            # Map dataset names to config path attributes
            dataset_path_map = {
                "FER+": "FER_PLUS_PATH",
                "FERPlus": "FER_PLUS_PATH",
                "RAF-DB": "RAF_DB_PATH",
                "RAFDB": "RAF_DB_PATH",
                "CK+": "CK_PLUS_PATH",
                "CKPlus": "CK_PLUS_PATH",
                "AffectNet": "AFFECTNET_PATH",
                "EMOTIC": "EMOTIC_PATH"
            }
            
            path_attr = dataset_path_map.get(dataset_name)
            if path_attr:
                self.data_dir = getattr(Config, path_attr, None)
            else:
                # Fallback: try to construct path name
                path_name = dataset_name.upper().replace('-', '_').replace('+', '_PLUS')
                self.data_dir = getattr(Config, f"{path_name}_PATH", None)
            
            if self.data_dir is None:
                raise ValueError(f"Dataset path not found for {dataset_name}. Please set it in config.py")
        
        # Load data
        self.data = self._load_dataset()
        
        # Filter by split
        if split in ["train", "val", "test"]:
            self.data = self.data[self.data['split'] == split].reset_index(drop=True)
    
    def _load_dataset(self):
        """Load dataset based on name"""
        if self.dataset_name == "RAF-DB" or self.dataset_name == "RAFDB":
            return self._load_raf_db_folder()
        elif self.dataset_name == "FERPlus" or self.dataset_name == "FER+":
            return self._load_fer_plus_folder()
        elif self.dataset_name == "AffectNet":
            return self._load_affectnet_folder()
        elif self.dataset_name == "CK+" or self.dataset_name == "CKPlus":
            return self._load_ck_plus_folder()
        elif self.dataset_name == "EMOTIC":
            return self._load_emotic()
        elif self.dataset_name == "FolderBased" or self.dataset_name == "Simple":
            return self._load_folder_based()
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
    
    def _load_raf_db(self):
        """Load RAF-DB dataset"""
        # RAF-DB structure: images in basic/Image/originalImage/
        # Labels in EmoLabel/list_patition_label.txt
        data = []
        image_dir = self.data_dir / "basic" / "Image" / "originalImage"
        label_file = self.data_dir / "EmoLabel" / "list_patition_label.txt"
        
        if not label_file.exists():
            print(f"Warning: {label_file} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    img_name = parts[0].split('.')[0] + '_aligned.jpg'
                    emotion_id = int(parts[1])
                    split_id = int(parts[2])
                    
                    # Map emotion ID to name
                    emotion_map = {
                        1: 'Surprise', 2: 'Fear', 3: 'Disgust', 4: 'Happiness',
                        5: 'Sadness', 6: 'Anger', 7: 'Neutral'
                    }
                    emotion = emotion_map.get(emotion_id, 'Neutral')
                    
                    # Map to binary label
                    label = Config.EMOTION_MAPPING['RAF-DB'].get(emotion, 0)
                    
                    # Map split
                    split_map = {1: 'train', 2: 'test'}
                    split_name = split_map.get(split_id, 'train')
                    
                    img_path = image_dir / img_name
                    if img_path.exists():
                        data.append({
                            'image_path': str(img_path),
                            'emotion': emotion,
                            'label': label,
                            'split': split_name
                        })
        
        df = pd.DataFrame(data)
        # Further split train into train/val
        if len(df) > 0:
            train_df = df[df['split'] == 'train']
            if len(train_df) > 0:
                val_size = int(len(train_df) * Config.VAL_SPLIT / (Config.TRAIN_SPLIT + Config.VAL_SPLIT))
                val_indices = train_df.sample(n=val_size, random_state=42).index
                df.loc[val_indices, 'split'] = 'val'
        
        return df
    
    def _load_fer_plus(self):
        """Load FER+ dataset"""
        # FER+ structure: images in FER2013Train/, FER2013Valid/, FER2013Test/
        # Labels in fer2013new.csv
        data = []
        csv_file = self.data_dir / "fer2013new.csv"
        
        if not csv_file.exists():
            print(f"Warning: {csv_file} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        df = pd.read_csv(csv_file)
        
        emotion_map = {
            'neutral': 0, 'happiness': 1, 'surprise': 2, 'sadness': 3,
            'anger': 4, 'disgust': 5, 'fear': 6, 'contempt': 7
        }
        
        for _, row in df.iterrows():
            usage = row['Usage']
            if usage not in ['Training', 'PublicTest', 'PrivateTest']:
                continue
            
            # Get emotion with highest votes
            emotion_scores = [row.get(f'emotion_{i}', 0) for i in range(8)]
            emotion_idx = np.argmax(emotion_scores)
            emotion = list(emotion_map.keys())[emotion_idx]
            
            # Map to binary label
            label = Config.EMOTION_MAPPING['FERPlus'].get(emotion, 0)
            
            # Map usage to split
            split_map = {'Training': 'train', 'PublicTest': 'val', 'PrivateTest': 'test'}
            split_name = split_map.get(usage, 'train')
            
            # Save image from pixels
            pixels = np.array(row['pixels'].split(), dtype=np.uint8).reshape(48, 48)
            img = Image.fromarray(pixels, mode='L').convert('RGB')
            
            # Create image path
            img_dir = self.data_dir / f"FER2013{split_name}"
            img_dir.mkdir(parents=True, exist_ok=True)
            img_path = img_dir / f"{emotion}_{row.name}.jpg"
            img.save(img_path)
            
            data.append({
                'image_path': str(img_path),
                'emotion': emotion,
                'label': label,
                'split': split_name
            })
        
        df_result = pd.DataFrame(data)
        # Further split train into train/val
        if len(df_result) > 0:
            train_df = df_result[df_result['split'] == 'train']
            if len(train_df) > 0:
                val_size = int(len(train_df) * Config.VAL_SPLIT / (Config.TRAIN_SPLIT + Config.VAL_SPLIT))
                val_indices = train_df.sample(n=val_size, random_state=42).index
                df_result.loc[val_indices, 'split'] = 'val'
        
        return df_result
    
    def _load_affectnet(self):
        """Load AffectNet dataset"""
        # AffectNet structure: images in Manually_Annotated_Images/
        # Labels in training.csv or validation.csv
        data = []
        split_file = self.data_dir / f"{self.split}.csv"
        
        if not split_file.exists():
            print(f"Warning: {split_file} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        df = pd.read_csv(split_file)
        
        emotion_map = {
            0: 'neutral', 1: 'happiness', 2: 'surprise', 3: 'sadness',
            4: 'anger', 5: 'disgust', 6: 'fear', 7: 'contempt'
        }
        
        for _, row in df.iterrows():
            emotion_id = int(row['emotion'])
            emotion = emotion_map.get(emotion_id, 'neutral')
            
            # Map to binary label
            label = Config.EMOTION_MAPPING['AffectNet'].get(emotion, 0)
            
            img_path = self.data_dir / "Manually_Annotated_Images" / row['subDirectory_filePath']
            
            if img_path.exists():
                data.append({
                    'image_path': str(img_path),
                    'emotion': emotion,
                    'label': label,
                    'split': self.split
                })
        
        df_result = pd.DataFrame(data)
        # Split into train/val/test
        if len(df_result) > 0 and self.split == 'train':
            val_size = int(len(df_result) * Config.VAL_SPLIT / (Config.TRAIN_SPLIT + Config.VAL_SPLIT))
            test_size = int(len(df_result) * Config.TEST_SPLIT)
            df_result = df_result.sample(frac=1, random_state=42).reset_index(drop=True)
            df_result.loc[:val_size, 'split'] = 'val'
            df_result.loc[val_size:val_size+test_size, 'split'] = 'test'
            df_result.loc[val_size+test_size:, 'split'] = 'train'
        
        return df_result
    
    def _load_ck_plus(self):
        """Load CK+ dataset"""
        # CK+ structure: images in cohn-kanade-images/
        # Labels in Emotion_labels.txt
        data = []
        image_dir = self.data_dir / "cohn-kanade-images"
        label_file = self.data_dir / "Emotion_labels.txt"
        
        if not image_dir.exists():
            print(f"Warning: {image_dir} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        emotion_map = {
            0: 'neutral', 1: 'anger', 2: 'contempt', 3: 'disgust',
            4: 'fear', 5: 'happiness', 6: 'sadness', 7: 'surprise'
        }
        
        # Load labels if available
        labels_dict = {}
        if label_file.exists():
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        key = parts[0]
                        emotion_id = int(parts[1])
                        labels_dict[key] = emotion_map.get(emotion_id, 'neutral')
        
        # Walk through directory structure
        for subject_dir in image_dir.iterdir():
            if not subject_dir.is_dir():
                continue
            for sequence_dir in subject_dir.iterdir():
                if not sequence_dir.is_dir():
                    continue
                
                # Get last frame (peak emotion)
                frames = sorted(sequence_dir.glob("*.png"))
                if len(frames) == 0:
                    continue
                
                last_frame = frames[-1]
                key = f"{subject_dir.name}/{sequence_dir.name}"
                emotion = labels_dict.get(key, 'neutral')
                
                # Map to binary label
                label = Config.EMOTION_MAPPING['CK+'].get(emotion, 0)
                
                data.append({
                    'image_path': str(last_frame),
                    'emotion': emotion,
                    'label': label,
                    'split': 'train'  # Will be split later
                })
        
        df = pd.DataFrame(data)
        # Split into train/val/test
        if len(df) > 0:
            df = df.sample(frac=1, random_state=42).reset_index(drop=True)
            train_size = int(len(df) * Config.TRAIN_SPLIT)
            val_size = int(len(df) * Config.VAL_SPLIT)
            df.loc[:train_size, 'split'] = 'train'
            df.loc[train_size:train_size+val_size, 'split'] = 'val'
            df.loc[train_size+val_size:, 'split'] = 'test'
        
        return df
    
    def _load_emotic(self):
        """Load EMOTIC dataset"""
        # EMOTIC structure: images in emotic/
        # Labels in annotations.csv
        data = []
        csv_file = self.data_dir / "annotations.csv"
        
        if not csv_file.exists():
            print(f"Warning: {csv_file} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        df = pd.read_csv(csv_file)
        
        for _, row in df.iterrows():
            # EMOTIC has continuous emotion scores
            anger_score = float(row.get('Anger', 0))
            
            # Threshold-based binary classification
            threshold = Config.EMOTION_MAPPING['EMOTIC']['threshold']
            label = 1 if anger_score >= threshold else 0
            
            img_path = self.data_dir / "emotic" / row['image_path']
            
            if img_path.exists():
                data.append({
                    'image_path': str(img_path),
                    'emotion': 'anger' if label == 1 else 'not_anger',
                    'label': label,
                    'split': row.get('split', 'train')
                })
        
        return pd.DataFrame(data)
    
    def _load_folder_based(self):
        """
        Load dataset from simple folder structure.
        
        Supports two folder structures:
        
        Structure 1 (Split-based):
        data/dataset_name/
          train/
            angry/ (or 1/)
            not_angry/ (or 0/)
          val/
            angry/
            not_angry/
          test/
            angry/
            not_angry/
        
        Structure 2 (Emotion-based, auto-split):
        data/dataset_name/
          angry/ (or 1/)
          not_angry/ (or 0/)
        """
        data = []
        data_dir = Path(self.data_dir)
        
        if not data_dir.exists():
            print(f"Warning: {data_dir} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        # Supported image extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # Emotion label mapping
        emotion_to_label = {
            'angry': 1, 'anger': 1, '1': 1,
            'not_angry': 0, 'not_anger': 0, 'neutral': 0, 'happy': 0, 
            'happiness': 0, 'sad': 0, 'sadness': 0, 'fear': 0, 
            'surprise': 0, 'disgust': 0, 'contempt': 0, '0': 0
        }
        
        # Check if split-based structure (Structure 1)
        has_splits = any((data_dir / split).exists() for split in ['train', 'val', 'test'])
        
        if has_splits:
            # Structure 1: Split-based
            for split_name in ['train', 'val', 'test']:
                split_dir = data_dir / split_name
                if not split_dir.exists():
                    continue
                
                # Look for emotion folders
                for emotion_folder in split_dir.iterdir():
                    if not emotion_folder.is_dir():
                        continue
                    
                    emotion_name = emotion_folder.name.lower()
                    label = emotion_to_label.get(emotion_name, 0)
                    
                    # Load all images in this folder
                    for img_file in emotion_folder.iterdir():
                        if img_file.suffix.lower() in image_extensions:
                            data.append({
                                'image_path': str(img_file),
                                'emotion': 'anger' if label == 1 else 'not_anger',
                                'label': label,
                                'split': split_name
                            })
        else:
            # Structure 2: Emotion-based, auto-split
            all_images = []
            
            for emotion_folder in data_dir.iterdir():
                if not emotion_folder.is_dir():
                    continue
                
                emotion_name = emotion_folder.name.lower()
                label = emotion_to_label.get(emotion_name, 0)
                
                # Load all images in this folder
                for img_file in emotion_folder.iterdir():
                    if img_file.suffix.lower() in image_extensions:
                        all_images.append({
                            'image_path': str(img_file),
                            'emotion': 'anger' if label == 1 else 'not_anger',
                            'label': label
                        })
            
            # Auto-split: 70% train, 15% val, 15% test
            if len(all_images) > 0:
                np.random.seed(42)
                np.random.shuffle(all_images)
                
                train_size = int(len(all_images) * Config.TRAIN_SPLIT)
                val_size = int(len(all_images) * Config.VAL_SPLIT)
                
                for i, item in enumerate(all_images):
                    if i < train_size:
                        item['split'] = 'train'
                    elif i < train_size + val_size:
                        item['split'] = 'val'
                    else:
                        item['split'] = 'test'
                    data.append(item)
        
        df = pd.DataFrame(data)
        
        if len(df) == 0:
            print(f"Warning: No images found in {data_dir}")
            print("Expected folder structure:")
            print("  Option 1: train/angry/, train/not_angry/, val/angry/, etc.")
            print("  Option 2: angry/, not_angry/ (will auto-split)")
        
        return df
    
    def _load_fer_plus_folder(self):
        """Load FER+ dataset from folder structure: train/validation/test with emotion subfolders"""
        data = []
        data_dir = Path(self.data_dir)
        
        if not data_dir.exists():
            print(f"Warning: {data_dir} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # Emotion to label mapping
        emotion_to_label = {
            'angry': 1, 'anger': 1,
            'not_angry': 0, 'not_anger': 0, 'neutral': 0, 'happy': 0, 
            'happiness': 0, 'sad': 0, 'sadness': 0, 'fear': 0, 
            'surprise': 0, 'suprise': 0, 'disgust': 0, 'contempt': 0
        }
        
        # Map split names (validation -> val)
        split_mapping = {'train': 'train', 'validation': 'val', 'test': 'test'}
        
        for split_folder in ['train', 'validation', 'test']:
            split_dir = data_dir / split_folder
            if not split_dir.exists():
                continue
            
            split_name = split_mapping.get(split_folder, split_folder)
            
            # Look for emotion folders
            for emotion_folder in split_dir.iterdir():
                if not emotion_folder.is_dir():
                    continue
                
                emotion_name = emotion_folder.name.lower()
                label = emotion_to_label.get(emotion_name, 0)
                
                # Load all images in this folder
                for img_file in emotion_folder.rglob('*'):
                    if img_file.is_file() and img_file.suffix.lower() in image_extensions:
                        data.append({
                            'image_path': str(img_file),
                            'emotion': 'anger' if label == 1 else 'not_anger',
                            'label': label,
                            'split': split_name
                        })
        
        return pd.DataFrame(data)
    
    def _load_affectnet_folder(self):
        """Load AffectNet dataset from folder structure: Train/Test with emotion subfolders"""
        data = []
        data_dir = Path(self.data_dir)
        
        if not data_dir.exists():
            print(f"Warning: {data_dir} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # Emotion to label mapping
        emotion_to_label = {
            'angry': 1, 'anger': 1,
            'not_angry': 0, 'not_anger': 0, 'neutral': 0, 'happy': 0, 
            'happiness': 0, 'sad': 0, 'sadness': 0, 'fear': 0, 
            'surprise': 0, 'disgust': 0, 'contempt': 0
        }
        
        # Map split names (Train -> train, Test -> test)
        split_mapping = {'train': 'train', 'test': 'test'}
        
        for split_folder in ['Train', 'Test']:
            split_dir = data_dir / split_folder
            if not split_dir.exists():
                continue
            
            split_name = split_mapping.get(split_folder.lower(), split_folder.lower())
            
            # Look for emotion folders
            for emotion_folder in split_dir.iterdir():
                if not emotion_folder.is_dir():
                    continue
                
                emotion_name = emotion_folder.name.lower()
                label = emotion_to_label.get(emotion_name, 0)
                
                # Load all images in this folder
                for img_file in emotion_folder.rglob('*'):
                    if img_file.is_file() and img_file.suffix.lower() in image_extensions:
                        data.append({
                            'image_path': str(img_file),
                            'emotion': 'anger' if label == 1 else 'not_anger',
                            'label': label,
                            'split': split_name
                        })
        
        df = pd.DataFrame(data)
        
        # Split train into train/val if needed
        if len(df) > 0:
            train_df = df[df['split'] == 'train']
            if len(train_df) > 0:
                val_size = int(len(train_df) * Config.VAL_SPLIT / (Config.TRAIN_SPLIT + Config.VAL_SPLIT))
                val_indices = train_df.sample(n=val_size, random_state=42).index
                df.loc[val_indices, 'split'] = 'val'
        
        return df
    
    def _load_raf_db_folder(self):
        """Load RAF-DB dataset from folder structure: DATASET/train and DATASET/test with CSV labels"""
        data = []
        data_dir = Path(self.data_dir)
        
        if not data_dir.exists():
            print(f"Warning: {data_dir} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        # Check if we have angry/not_angry folders (simpler structure)
        angry_dir = data_dir / "angry"
        not_angry_dir = data_dir / "not_angry"
        
        if angry_dir.exists() or not_angry_dir.exists():
            # Use simple folder structure
            all_images = []
            
            for label, folder in [(1, angry_dir), (0, not_angry_dir)]:
                if folder.exists():
                    for img_file in folder.rglob('*'):
                        if img_file.is_file() and img_file.suffix.lower() in image_extensions:
                            all_images.append({
                                'image_path': str(img_file),
                                'emotion': 'anger' if label == 1 else 'not_anger',
                                'label': label
                            })
            
            # Auto-split
            if len(all_images) > 0:
                np.random.seed(42)
                np.random.shuffle(all_images)
                
                train_size = int(len(all_images) * Config.TRAIN_SPLIT)
                val_size = int(len(all_images) * Config.VAL_SPLIT)
                
                for i, item in enumerate(all_images):
                    if i < train_size:
                        item['split'] = 'train'
                    elif i < train_size + val_size:
                        item['split'] = 'val'
                    else:
                        item['split'] = 'test'
                    data.append(item)
        else:
            # Use DATASET/train and DATASET/test structure with CSV labels
            dataset_dir = data_dir / "DATASET"
            train_csv = data_dir / "train_labels.csv"
            test_csv = data_dir / "test_labels.csv"
            
            # Load labels from CSV if available
            train_labels = {}
            test_labels = {}
            
            if train_csv.exists():
                try:
                    train_df = pd.read_csv(train_csv)
                    # Assuming CSV has columns like 'image_name' and 'emotion' or 'label'
                    for _, row in train_df.iterrows():
                        img_name = str(row.get('image_name', row.get('image', '')))
                        emotion = str(row.get('emotion', row.get('label', '0'))).lower()
                        # Map emotion to binary label
                        label = 1 if 'angry' in emotion or 'anger' in emotion else 0
                        train_labels[img_name] = label
                except Exception as e:
                    print(f"Warning: Could not load train_labels.csv: {e}")
            
            if test_csv.exists():
                try:
                    test_df = pd.read_csv(test_csv)
                    for _, row in test_df.iterrows():
                        img_name = str(row.get('image_name', row.get('image', '')))
                        emotion = str(row.get('emotion', row.get('label', '0'))).lower()
                        label = 1 if 'angry' in emotion or 'anger' in emotion else 0
                        test_labels[img_name] = label
                except Exception as e:
                    print(f"Warning: Could not load test_labels.csv: {e}")
            
            # Load images from DATASET folders
            if dataset_dir.exists():
                for split_name in ['train', 'test']:
                    split_dir = dataset_dir / split_name
                    if not split_dir.exists():
                        continue
                    
                    labels_dict = train_labels if split_name == 'train' else test_labels
                    
                    for img_file in split_dir.rglob('*'):
                        if img_file.is_file() and img_file.suffix.lower() in image_extensions:
                            img_name = img_file.name
                            # Try to get label from CSV, default to 0
                            label = labels_dict.get(img_name, labels_dict.get(img_file.stem, 0))
                            
                            data.append({
                                'image_path': str(img_file),
                                'emotion': 'anger' if label == 1 else 'not_anger',
                                'label': label,
                                'split': split_name
                            })
        
        df = pd.DataFrame(data)
        
        # Split train into train/val if needed
        if len(df) > 0:
            train_df = df[df['split'] == 'train']
            if len(train_df) > 0:
                val_size = int(len(train_df) * Config.VAL_SPLIT / (Config.TRAIN_SPLIT + Config.VAL_SPLIT))
                val_indices = train_df.sample(n=val_size, random_state=42).index
                df.loc[val_indices, 'split'] = 'val'
        
        return df
    
    def _load_ck_plus_folder(self):
        """Load CK+ dataset from folder structure: angry/not_angry folders"""
        data = []
        data_dir = Path(self.data_dir)
        
        if not data_dir.exists():
            print(f"Warning: {data_dir} not found. Returning empty dataset.")
            return pd.DataFrame(columns=['image_path', 'emotion', 'label', 'split'])
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        
        all_images = []
        
        # Load from angry and not_angry folders
        for label, folder_name in [(1, 'angry'), (0, 'not_angry')]:
            folder = data_dir / folder_name
            if folder.exists():
                for img_file in folder.rglob('*'):
                    if img_file.is_file() and img_file.suffix.lower() in image_extensions:
                        all_images.append({
                            'image_path': str(img_file),
                            'emotion': 'anger' if label == 1 else 'not_anger',
                            'label': label
                        })
        
        # Auto-split: 70% train, 15% val, 15% test
        if len(all_images) > 0:
            np.random.seed(42)
            np.random.shuffle(all_images)
            
            train_size = int(len(all_images) * Config.TRAIN_SPLIT)
            val_size = int(len(all_images) * Config.VAL_SPLIT)
            
            for i, item in enumerate(all_images):
                if i < train_size:
                    item['split'] = 'train'
                elif i < train_size + val_size:
                    item['split'] = 'val'
                else:
                    item['split'] = 'test'
                data.append(item)
        
        return pd.DataFrame(data)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = row['image_path']
        label = row['label']
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), color='black')
        
        # Face detection and alignment if detector is provided
        if self.face_detector is not None:
            aligned_face = self.face_detector.detect_and_align(image)
            if aligned_face is not None:
                image = aligned_face
            else:
                # If no face detected, resize original image
                image = image.resize((224, 224), Image.LANCZOS)
        else:
            image = image.resize((224, 224), Image.LANCZOS)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)

