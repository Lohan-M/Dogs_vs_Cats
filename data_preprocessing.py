from torchvision import datasets, transforms
import torch
from torch.utils.data import DataLoader, random_split
from copy import copy

full_set = datasets.ImageFolder(
    root="data/PetImages",
    transform=transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
)

train_set, val_set, test_set = random_split(full_set, [0.7, 0.15, 0.15], generator=torch.Generator().manual_seed(42))

train_set.dataset = copy(full_set)
val_set.dataset = copy(full_set)
test_set.dataset = copy(full_set)
