import os
import torch
import numpy as np
import logging
from tqdm import tqdm
from model import CNN
from dataset import load_dataset, visualize_dataset
import copy

NUM_EPOCHS = 10
LOCAL_ITERS = 2
VISUALIZE_DATA = False
BATCH_SIZE = 5
NUM_CLIENTS = 2
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DATASET = "mnist"
print("Using device:", DEVICE)

def federated_average(client_params):
    global_params = copy.deepcopy(client_params[0])
    for key in global_params.keys():
        for client_state in client_params[1:]:
            global_params[key] += client_state[key]
        global_params[key] /= len(client_params)
    return global_params

def train_local_model(model, device, dataset, local_iters):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()

    total_loss = 0.0
    for _ in range(local_iters):
        for data, target in tqdm(dataset, total=len(dataset), leave=False):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * data.size(0)
    return model.state_dict(), total_loss / (local_iters * len(dataset))

def evaluate_model(model, dataloader):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0

    with torch.no_grad():
        for data, target in tqdm(dataloader, total=len(dataloader), leave=False):
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model(data)
            total_loss += criterion(output, target).item() * data.size(0)
            correct += output.argmax(dim=1).eq(target).sum().item()

    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = correct / len(dataloader.dataset)
    return avg_loss, accuracy

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    log_file = f"results/log_federated_{DATASET}_{NUM_EPOCHS}_{NUM_CLIENTS}_{LOCAL_ITERS}.log"
    logging.basicConfig(filename=log_file, level=logging.INFO)
    logger = logging.getLogger()

    train_data, val_data, test_data = load_dataset(val_split=0.2, batch_size=BATCH_SIZE, dataset=DATASET)
    if VISUALIZE_DATA:
        visualize_dataset([train_data, val_data, test_data])

    client_data = [[] for _ in range(NUM_CLIENTS)]
    for idx, (data, target) in enumerate(train_data):
        client_data[idx % NUM_CLIENTS].append((data, target))

    global_model = CNN().to(DEVICE)
    global_params = global_model.state_dict()
    best_val_loss = np.inf

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        client_params, client_losses = [], []

        for client_id in range(NUM_CLIENTS):
            local_model = copy.deepcopy(global_model)
            client_dataset = client_data[client_id]
            params, loss = train_local_model(local_model, DEVICE, client_dataset, LOCAL_ITERS)
            client_params.append(params)
            client_losses.append(loss)

        global_params = federated_average(client_params)
        global_model.load_state_dict(global_params)

        avg_train_loss = np.mean(client_losses)
        val_loss, val_accuracy = evaluate_model(global_model, val_data)
        logger.info(f"Epoch {epoch}: Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(global_model.state_dict(), f"models/{DATASET}_{NUM_CLIENTS}_federated_best.pth")
            logger.info("Best model saved.")

    global_model.load_state_dict(torch.load(f"models/{DATASET}_{NUM_CLIENTS}_federated_best.pth"))
    test_loss, test_accuracy = evaluate_model(global_model, test_data)
    logger.info(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")