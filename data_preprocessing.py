from torchvision import datasets, transforms
import torch
from torch.utils.data import DataLoader, random_split

dataset = datasets.ImageFolder(
    root="data/PetImages",
    transform=transforms.ToTensor()
)

#train_set, val_set = random_split(train_set, [], generator=torch.Generator().manual_seed(42))

#train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
#test_loader = DataLoader(test_set, batch_size=64, shuffle=True)

print(len(dataset))
print(dataset[0])