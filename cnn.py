import torch
import torch.nn as nn
import math
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import random
from tqdm.auto import tqdm
import data_preprocessing
from torchvision.models import resnet18, ResNet18_Weights


random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CNN_Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if stride != 1 or in_channels != out_channels else nn.Identity()

    def forward(self, x):
        output = self.convs(x) + self.skip(x)
        return torch.relu(output)

class ResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            CNN_Block(16, 16, stride=1),
            CNN_Block(16, 16, stride=1),

            CNN_Block(16, 32, stride=2),
            CNN_Block(32, 32, stride=1),

            CNN_Block(32, 64, stride=2),
            CNN_Block(64, 64, stride=1),

            CNN_Block(64, 128, stride=2),
            CNN_Block(128, 128, stride=1)
        )

        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        output = self.network(x)
        output = nn.AdaptiveAvgPool2d(1)(output)
        output = torch.flatten(output, 1)
        return self.fc(output)


def train(model, train_set, val_set, optimizer=None):
    epochs = 50
    if optimizer == None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.BCEWithLogitsLoss()
    train_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.RandomAffine(
            degrees=30,
            translate=(0.2,0.2),
            scale=(0.8,1.2)
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    patience = 10
    epochs_wo_improv = 0
    best_val_loss = math.inf
    pbar = tqdm(range(epochs), desc="Training")
    for epoch in pbar:
        epoch_train_loss = 0
        train_set.dataset.transform = train_transform
        train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).float()
            optimizer.zero_grad()
            outputs = model(X_batch).flatten()
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        epoch_train_loss /= len(train_loader)

        epoch_val_loss = 0
        correct = 0
        total = 0
        val_loader = DataLoader(val_set, batch_size=64, shuffle=False)
        model.eval()
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device).float()
                outputs = model(X_batch).flatten()
                preds = (outputs > 0)
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)
                loss = criterion(outputs, y_batch)
                epoch_val_loss += loss.item()
        scheduler.step()
        epoch_val_loss /= len(val_loader)
        val_acc = correct/total
        pbar.set_postfix(
            train_loss = f"{epoch_train_loss:.4f}",
            val_loss = f"{epoch_val_loss:.4f}",
            accuracy=f"{val_acc:.4f}"
        )
        """if epoch == 0 or (epoch+1)%10 == 0:
            print(f"Epoch {epoch}/{epochs}: train loss = {epoch_train_loss} - val loss = {epoch_val_loss} - accuracy = {val_acc}")"""
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_wo_improv = 0
            torch.save(model.state_dict(), "best_model_pretrained.pt")
        else:
            epochs_wo_improv += 1
            if epochs_wo_improv >= patience:
                break

class_names = {
    0: "Cat",
    1: "Dog" 
}

def test(model, test_set):
    criterion = nn.BCEWithLogitsLoss()
    full_outputs = []
    full_labels = []
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False)
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).float()
            outputs = model(X_batch).flatten()
            preds = (outputs > 0)
            full_outputs.append(preds)
            full_labels.append(y_batch)

    full_outputs = torch.cat(full_outputs).flatten()
    full_labels = torch.cat(full_labels).flatten()
    accuracy = (full_outputs == full_labels).sum().item()/len(full_labels)
    print(accuracy)
    test_set.dataset.transform = transforms.ToTensor()
    fig, axes = plt.subplots(5, 5)
    for i, ax in enumerate(axes.flat):
        img, label = test_set[i]
        ax.imshow(img.permute(1,2,0))
        ax.set_title(f"Label: {class_names[full_outputs[i].item()]}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    """model = ResNet(1)
    model.to(device)
    train(model, data_preprocessing.train_set, data_preprocessing.val_set)"""
    
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(
        model.fc.in_features,
        1
    )
    model.to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.layer4.parameters(), "lr": 1e-5, "weight_decay": 1e-4}, 
        {"params": model.fc.parameters(), "lr": 1e-3, "weight_decay": 1e-4}
        ])
    train(model, data_preprocessing.train_set, data_preprocessing.val_set, optimizer)

    best_model = resnet18()
    best_model.fc = nn.Linear(best_model.fc.in_features, 1)
    best_model.load_state_dict(torch.load("best_model_pretrained.pt"))
    best_model.to(device)
    test(best_model, data_preprocessing.test_set)