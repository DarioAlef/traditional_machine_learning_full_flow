import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import mlflow
import mlflow.pytorch

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Fashion_MNIST_ResNet")

from src.pytorch_model import FashionCNN, get_resnet_model

def load_data():
    """Download and load data into PyTorch tensors."""
    print("Downloading dataset...")
    path = kagglehub.dataset_download("zalando-research/fashionmnist")
    
    train_csv = os.path.join(path, "fashion-mnist_train.csv")
    test_csv = os.path.join(path, "fashion-mnist_test.csv")
    
    print("Loading CSV files...")
    df_train = pd.read_csv(train_csv)
    df_test = pd.read_csv(test_csv)
    
    y_train = torch.tensor(df_train['label'].values, dtype=torch.long)
    X_train = torch.tensor(df_train.drop(columns=['label']).values, dtype=torch.float32)
    
    y_test = torch.tensor(df_test['label'].values, dtype=torch.long)
    X_test = torch.tensor(df_test.drop(columns=['label']).values, dtype=torch.float32)
    
    X_train = X_train.view(-1, 1, 28, 28) / 255.0
    X_test = X_test.view(-1, 1, 28, 28) / 255.0
    
    return X_train, y_train, X_test, y_test

def save_confusion_matrix(y_true, y_pred, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix - Fashion MNIST (ResNet)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    output_path = os.path.join(output_dir, 'confusion_matrix_resnet.png')
    plt.savefig(output_path)
    plt.close()
    print(f"Confusion matrix saved to {output_path}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    X_train, y_train, X_test, y_test = load_data()
    
    full_train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    
    val_size = int(0.1 * len(full_train_dataset))
    train_size = len(full_train_dataset) - val_size
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    model = get_resnet_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    patience = 15
    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    epochs = 100
    print("Starting training...")
    
    mlflow.start_run()
    mlflow.log_params({
        "epochs": epochs,
        "batch_size": 128,
        "learning_rate": 0.001,
        "patience": patience,
        "device": str(device)
    })
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        mlflow.log_metrics({
            "train_loss": train_loss,
            "val_loss": val_loss
        }, step=epoch)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_wts = copy.deepcopy(model.state_dict())
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    print("Restoring best model weights...")
    model.load_state_dict(best_model_wts)
    
    print("Evaluating on test set...")
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    save_confusion_matrix(all_labels, all_preds, 'outputs')
    
    mlflow.pytorch.log_model(model, "model")
    mlflow.log_artifact(os.path.join('outputs', 'confusion_matrix_resnet.png'))
    mlflow.end_run()
    
    print("Done!")

if __name__ == "__main__":
    main()
