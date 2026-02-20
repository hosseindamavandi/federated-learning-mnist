import os
import torch
import numpy as np
import logging
from tqdm import tqdm
from model import CNN
import matplotlib.pyplot as plt
from dataset import load_dataset, visualize_dataset

# Configuration
NUM_EPOCHS = 10
VISUALIZE_DATA = False
BATCH_SIZE = 5
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATASET = "mnist"
print('Using device:', DEVICE)

def train_model(model, device, dataloader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0

    for _, (inputs, labels) in tqdm(enumerate(dataloader), total=len(dataloader.dataset) // BATCH_SIZE):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)

    return total_loss / len(dataloader.dataset)

def evaluate_model(model, dataloader, loss_fn):
    model.eval()
    total_loss = 0.0
    correct_predictions = 0

    with torch.no_grad():
        for _, (inputs, labels) in tqdm(enumerate(dataloader), total=len(dataloader.dataset) // BATCH_SIZE):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            total_loss += loss.item() * inputs.size(0)
            predictions = outputs.argmax(dim=1)
            correct_predictions += (predictions == labels).sum().item()

    accuracy = correct_predictions / len(dataloader.dataset)
    return total_loss / len(dataloader.dataset), accuracy

if __name__ == "__main__":
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    log_file = f"results/log_baseline_{DATASET}_{NUM_EPOCHS}.log"
    logging.basicConfig(filename=log_file, level=logging.INFO)
    logger = logging.getLogger()

    train_data, val_data, test_data = load_dataset(val_split=0.2, batch_size=BATCH_SIZE, dataset=DATASET)
    if VISUALIZE_DATA:
        visualize_dataset([train_data, val_data, test_data])

    model = CNN().to(DEVICE)
    loss_function = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_val_loss = np.inf
    train_losses, val_losses = [], []

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        train_loss = train_model(model, DEVICE, train_data, loss_function, optimizer)
        val_loss, val_accuracy = evaluate_model(model, val_data, loss_function)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        logger.info(f"Epoch {epoch}/{NUM_EPOCHS} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/mnist_best_model.pth")
            logger.info("Model saved: Validation loss improved")

    model.load_state_dict(torch.load("models/mnist_best_model.pth"))
    test_loss, test_accuracy = evaluate_model(model, test_data, loss_function)
    logger.info(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")