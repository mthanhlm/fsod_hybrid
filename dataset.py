import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import random
from collections import defaultdict


class DOTADataset(Dataset):
    """Dataset for DOTA format with oriented bounding boxes."""
    
    def __init__(self, images_dir, labels_dir, top_k_classes=5, image_size=512, augment=False):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.image_size = image_size
        self.augment = augment
        
        # Top 5 classes based on frequency
        all_classes = ['small-vehicle', 'ship', 'large-vehicle', 'plane', 'harbor']
        self.class_names = all_classes[:top_k_classes]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)
        
        # Load and organize data
        self.data = self._load_data()
        self.class_to_images = self._organize_by_class()
        
        # Transforms
        self.transform = self._get_transforms()
        
    def _load_data(self):
        """Load all images and their annotations."""
        data = []
        label_files = [f for f in os.listdir(self.labels_dir) if f.endswith('.txt')]
        
        for label_file in label_files:
            img_id = label_file.replace('.txt', '')
            img_path = os.path.join(self.images_dir, f"{img_id}.png")
            
            if not os.path.exists(img_path):
                continue
                
            label_path = os.path.join(self.labels_dir, label_file)
            annotations = self._parse_label(label_path)
            
            # Filter to only include images with target classes
            filtered_annots = [a for a in annotations if a['class'] in self.class_names]
            if filtered_annots:
                data.append({
                    'image_id': img_id,
                    'image_path': img_path,
                    'annotations': filtered_annots
                })
        
        return data
    
    def _parse_label(self, label_path):
        """Parse DOTA format label file."""
        annotations = []
        with open(label_path, 'r') as f:
            lines = f.readlines()
            
        for line in lines[2:]:  # Skip header lines
            parts = line.strip().split()
            if len(parts) < 9:
                continue
                
            # Parse oriented bounding box (8 coordinates)
            coords = [float(parts[i]) for i in range(8)]
            class_name = parts[8]
            
            # Convert to axis-aligned bounding box
            x_coords = coords[0::2]
            y_coords = coords[1::2]
            xmin, xmax = min(x_coords), max(x_coords)
            ymin, ymax = min(y_coords), max(y_coords)
            
            annotations.append({
                'bbox': [xmin, ymin, xmax, ymax],
                'class': class_name
            })
        
        return annotations
    
    def _organize_by_class(self):
        """Organize images by class for episodic sampling."""
        class_to_images = defaultdict(list)
        
        for idx, item in enumerate(self.data):
            classes_in_image = set([ann['class'] for ann in item['annotations']])
            for cls in classes_in_image:
                if cls in self.class_names:
                    class_to_images[cls].append(idx)
        
        return class_to_images
    
    def _get_transforms(self):
        """Get image transforms."""
        if self.augment:
            return transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load image
        image = Image.open(item['image_path']).convert('RGB')
        orig_w, orig_h = image.size
        
        # Transform image
        image_tensor = self.transform(image)
        
        # Scale bounding boxes
        scale_x = self.image_size / orig_w
        scale_y = self.image_size / orig_h
        
        boxes = []
        labels = []
        for ann in item['annotations']:
            bbox = ann['bbox']
            scaled_bbox = [
                bbox[0] * scale_x,
                bbox[1] * scale_y,
                bbox[2] * scale_x,
                bbox[3] * scale_y
            ]
            boxes.append(scaled_bbox)
            labels.append(self.class_to_idx[ann['class']])
        
        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long)
        
        return {
            'image': image_tensor,
            'boxes': boxes,
            'labels': labels,
            'image_id': item['image_id']
        }


class EpisodicSampler:
    """Sampler for N-way K-shot episodic training."""
    
    def __init__(self, dataset, n_way=5, k_shot=20, n_query=5, n_episodes=100):
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.n_episodes = n_episodes
        self.class_to_images = dataset.class_to_images
        self.class_names = dataset.class_names
        
    def __len__(self):
        return self.n_episodes
    
    def __iter__(self):
        for _ in range(self.n_episodes):
            # Sample N classes
            if self.n_way <= len(self.class_names):
                episode_classes = random.sample(self.class_names, self.n_way)
            else:
                episode_classes = self.class_names
            
            support_set = []
            query_set = []
            
            for cls in episode_classes:
                # Get images containing this class
                available_images = self.class_to_images[cls]
                
                if len(available_images) < self.k_shot + self.n_query:
                    # If not enough images, sample with replacement
                    sampled = random.choices(available_images, k=self.k_shot + self.n_query)
                else:
                    sampled = random.sample(available_images, self.k_shot + self.n_query)
                
                support_set.extend(sampled[:self.k_shot])
                query_set.extend(sampled[self.k_shot:])
            
            # Yield episode
            yield {
                'support': support_set,
                'query': query_set,
                'classes': episode_classes
            }


def collate_fn(batch):
    """Custom collate function for batching."""
    return batch


def create_dataloaders(images_dir, labels_dir, n_way=5, k_shot=20, n_query=5,
                       train_episodes=1000, val_episodes=200, image_size=512, top_k_classes=5):
    """Create train and validation datasets."""
    
    # Create datasets
    train_dataset = DOTADataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        top_k_classes=top_k_classes,
        image_size=image_size,
        augment=True
    )
    
    val_dataset = DOTADataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        top_k_classes=top_k_classes,
        image_size=image_size,
        augment=False
    )
    
    print(f"Total images: {len(train_dataset)}")
    print(f"Classes: {train_dataset.class_names}")
    for cls in train_dataset.class_names:
        print(f"  {cls}: {len(train_dataset.class_to_images[cls])} images")
    
    return train_dataset, val_dataset

