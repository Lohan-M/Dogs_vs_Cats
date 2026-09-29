import torch
import torch.nn as nn
import math
import data_preprocessing

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential()
    def forward(self, x):
        return self.network(x)


def train(model, train_loader, val_loader):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    epochs = 50
    patience = 10
    epochs_wo_improv = 0
    best_val_loss = math.inf
    for epoch in range(epochs):
        epoch_train_loss = 0
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion (outputs, y_batch)
            epoch_train_loss += loss.item()
            loss.backward()
            optimizer.step()
        epoch_train_loss /= len(train_loader)

        epoch_val_loss = 0
        correct = 0
        total = 0
        model.eval()
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                preds = outputs.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += len(y_batch)
                loss = criterion(outputs, y_batch)
                epoch_val_loss += loss.item()
        epoch_val_loss /= len(val_loader)
        accuracy = correct/total

        if epoch == 0 or (epoch+1)%10 == 0:
            print(f"Epoch {epoch}/{epochs}: train loss = {epoch_train_loss} - val loss = {epoch_val_loss} - accuracy = {accuracy}")
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_wo_improv = 0
        else:
            epochs_wo_improv += 1
            if epochs_wo_improv > patience:
                break

if __name__ == "__main__":
    model = CNN()
    train(model, data_preprocessing)