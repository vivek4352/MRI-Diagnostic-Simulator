#!/usr/bin/env python3
"""
Swasthya Sathi MRI Diagnostic Simulator - Model Training & ONNX Export Script
This script trains a pre-trained ResNet18 on a binary classification dataset
(Normal vs Abnormal MRI scans) and exports the trained model to ONNX format
(opset_version=11) suitable for on-device edge deployment with WebGPU.
"""

import os
import argparse
import time
import ssl

ssl._create_default_https_context = ssl._create_unverified_context
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from PIL import Image
import numpy as np

# Handle older/newer torchvision versions gracefully
try:
    from torchvision.models import ResNet18_Weights
except ImportError:
    ResNet18_Weights = None


class SyntheticMRIDataset(torch.utils.data.Dataset):
    """
    A synthetic dataset generator that creates random in-memory PIL images.
    Used for testing the script or exporting a dummy trained model
    without needing an external dataset.
    """
    def __init__(self, size=64, transform=None):
        self.size = size
        self.transform = transform
        self.classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
        self.class_to_idx = {'glioma': 0, 'meningioma': 1, 'notumor': 2, 'pituitary': 3}

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # Create a random RGB image representing a simulated brain scan
        img_array = np.random.randint(20, 150, (256, 256, 3), dtype=np.uint8)
        
        # Add a central circle representing the brain outline
        y, x = np.ogrid[:256, :256]
        mask = (x - 128)**2 + (y - 128)**2 <= 90**2
        img_array[~mask] = 0
        
        # For abnormal scans, simulate a bright "tumor" lesion/blob
        label = idx % 2  # 0: abnormal, 1: normal
        if label == 0:
            tumor_mask = (x - 110)**2 + (y - 110)**2 <= 20**2
            img_array[tumor_mask & mask] = np.random.randint(200, 255)
            
        img = Image.fromarray(img_array)

        if self.transform:
            img = self.transform(img)

        return img, label


def resolve_dir_with_aliases(base_dir, aliases):
    """
    Finds a subdirectory inside base_dir matching any of the specified aliases case-insensitively.
    """
    if not os.path.exists(base_dir):
        return None
    
    # Check case-sensitive direct matches first
    for alias in aliases:
        path = os.path.join(base_dir, alias)
        if os.path.exists(path):
            return path
            
    # Check case-insensitive matches
    try:
        contents = os.listdir(base_dir)
    except OSError:
        return None
        
    contents_lower = {name.lower(): name for name in contents}
    for alias in aliases:
        alias_lower = alias.lower()
        if alias_lower in contents_lower:
            return os.path.join(base_dir, contents_lower[alias_lower])
            
    return None


class FourClassMRIImageFolder(datasets.ImageFolder):
    """
    A custom ImageFolder that automatically maps multi-class brain tumor dataset
    (glioma, meningioma, pituitary, notumor) to a specific target mapping:
    - glioma -> 0
    - meningioma -> 1
    - notumor -> 2
    - pituitary -> 3
    """
    def __init__(self, root, transform=None, *args, **kwargs):
        super().__init__(root, transform=transform, *args, **kwargs)
        self.original_classes = list(self.classes)
        
        # Override classes to represent 4-class classification in specific order
        self.classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
        self.class_to_idx = {
            'glioma': 0,
            'meningioma': 1,
            'notumor': 2,
            'pituitary': 3
        }
        
    def __getitem__(self, index):
        path, original_target = self.samples[index]
        original_class_name = self.original_classes[original_target].lower()
        
        # Map original folder names to target indices
        if 'glioma' in original_class_name:
            new_target = 0
        elif 'meningioma' in original_class_name:
            new_target = 1
        elif 'notumor' in original_class_name or 'no_tumor' in original_class_name or 'normal' in original_class_name:
            new_target = 2
        elif 'pituitary' in original_class_name:
            new_target = 3
        else:
            new_target = 2 # default fallback
            
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            new_target = self.target_transform(new_target)
            
        return sample, new_target


def get_data_loaders(data_dir, batch_size=32, num_workers=0, mock=False):
    """
    Sets up the training and validation data loaders.
    """
    # Training augmentations + normalizations
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Validation normalizations
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    if mock:
        print("[INFO] Creating synthetic dataset for testing/mock export...")
        train_dataset = SyntheticMRIDataset(size=128, transform=train_transform)
        val_dataset = SyntheticMRIDataset(size=64, transform=val_transform)
        classes = train_dataset.classes
    else:
        # Check for train directory using aliases (case-insensitive)
        train_dir = resolve_dir_with_aliases(data_dir, ['train', 'Training', 'training'])
        # Check for val directory using aliases (case-insensitive)
        val_dir = resolve_dir_with_aliases(data_dir, ['val', 'Testing', 'test', 'validation'])

        if not train_dir:
            raise FileNotFoundError(f"Could not find training directory in {data_dir} (tried 'train', 'Training', 'training')")
        if not val_dir:
            raise FileNotFoundError(f"Could not find validation/testing directory in {data_dir} (tried 'val', 'Testing', 'test', 'validation')")

        train_dataset = FourClassMRIImageFolder(root=train_dir, transform=train_transform)
        val_dataset = FourClassMRIImageFolder(root=val_dir, transform=val_transform)
        classes = train_dataset.classes

    print(f"[INFO] Train Dataset: {len(train_dataset)} samples")
    print(f"[INFO] Validation/Test Dataset: {len(val_dataset)} samples")
    print(f"[INFO] Classes detected: {classes} (mapping: {train_dataset.class_to_idx})")
    if not mock:
        print(f"[INFO] Original subclasses mapped: {train_dataset.original_classes}")

    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return train_loader, val_loader, len(classes)


def build_resnet18(num_classes=2, freeze_backbone=False):
    """
    Initializes a pre-trained ResNet18 model and prepares the classification head.
    """
    print("[INFO] Loading pre-trained ResNet18 model...")
    if ResNet18_Weights is not None:
        model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    else:
        model = models.resnet18(pretrained=True)

    if freeze_backbone:
        print("[INFO] Freezing early feature extractor layers...")
        for param in model.parameters():
            param.requires_grad = False

    # Replace classification head (fully connected layer)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler=None, num_epochs=10, device='cpu'):
    """
    Runs the model training and validation loops.
    """
    model = model.to(device)
    print(f"[INFO] Starting training on device: {device}")
    
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 30)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = 0
            total_samples = 0

            for inputs, labels in dataloader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # Forward pass
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward pass + optimization only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                total_samples += inputs.size(0)

            epoch_loss = running_loss / total_samples
            epoch_acc = running_corrects.float() / total_samples

            print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            # Keep track of the best checkpoint
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), 'best_model.pth')
                print("[INFO] Saved new best validation model checkpoint.")

        if scheduler is not None:
            scheduler.step()

    time_elapsed = time.time() - start_time
    print(f"\n[INFO] Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"[INFO] Best Val Accuracy: {best_acc:.4f}")

    # Load best weights back
    if os.path.exists('best_model.pth'):
        model.load_state_dict(torch.load('best_model.pth'))
    return model


def export_onnx(model, output_path='mri_model.onnx'):
    """
    Exports a PyTorch model to ONNX format (opset_version=11) for edge/WebGPU deployment.
    """
    model.eval()
    
    # Create representative input tensor: (BatchSize, Channels, Height, Width)
    dummy_input = torch.randn(1, 3, 224, 224, requires_grad=False)
    
    # Move both model and dummy input to CPU to ensure device-independent export
    model = model.to('cpu')
    dummy_input = dummy_input.to('cpu')

    print(f"[INFO] Exporting model to ONNX format...")
    print(f"       - Target File: {output_path}")
    print(f"       - Opset Version: 11")
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    print("[INFO] Model exported successfully!")


def main():
    parser = argparse.ArgumentParser(description="Train ResNet18 MRI classifier and export to ONNX.")
    parser.add_argument('--data_dir', type=str, default='dataset', help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--output', type=str, default='mri_model.onnx', help='Path to output ONNX file')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of data loader worker processes')
    parser.add_argument('--mock', action='store_true', help='Use synthetic data for script test run')
    
    args = parser.parse_args()

    # Determine execution device: Apple Silicon (MPS), Nvidia (CUDA), or fallback CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Load Data
    try:
        train_loader, val_loader, num_classes = get_data_loaders(
            args.data_dir, 
            batch_size=args.batch_size, 
            num_workers=args.num_workers,
            mock=args.mock
        )
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("[SUGGESTION] Run this script with the '--mock' flag to run a synthetic test build without a dataset.")
        return

    # Build model
    model = build_resnet18(num_classes=num_classes, freeze_backbone=False)

    # Set Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # Train model
    model = train_model(
        model, 
        train_loader, 
        val_loader, 
        criterion, 
        optimizer, 
        scheduler=scheduler,
        num_epochs=args.epochs, 
        device=device
    )

    # Export to ONNX
    export_onnx(model, args.output)


if __name__ == '__main__':
    main()
