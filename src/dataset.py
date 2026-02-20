import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

DATA_DIR = "./data/"

def create_dataloader(dataset_class, val_split=0.2, batch_size=5, transform=None):
    if transform is None:
        transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = dataset_class(root=DATA_DIR, train=True, download=True, transform=transform)
    test_dataset = dataset_class(root=DATA_DIR, train=False, download=True, transform=transform)

    val_size = int(val_split * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"{'-'*30} DATASET {'-'*30}")
    print(f"Train Set size: {len(train_dataset)}")
    print(f"Validation Set size: {len(val_dataset)}")
    print(f"Test Set size: {len(test_dataset)}")
    return train_loader, val_loader, test_loader

def mnist_loader(val_split=0.2, batch_size=5):
    return create_dataloader(datasets.MNIST, val_split=val_split, batch_size=batch_size)

def fashion_mnist_loader(val_split=0.2, batch_size=5):
    return create_dataloader(datasets.FashionMNIST, val_split=val_split, batch_size=batch_size)

def load_dataset(val_split=0.2, batch_size=5, dataset="mnist"):
    if dataset.lower() == "mnist":
        return mnist_loader(val_split, batch_size)
    elif dataset.lower() == "fashion_mnist":
        return fashion_mnist_loader(val_split, batch_size)
    else:
        raise ValueError(f"Dataset '{dataset}' is not supported.")

def visualize_dataset(dataloaders):
    fig, axes = plt.subplots(nrows=3, ncols=5, figsize=(15, 9))
    titles = ["Train Set", "Validation Set", "Test Set"]

    for i, (loader, title) in enumerate(zip(dataloaders, titles)):
        data_iter = iter(loader)
        images, _ = next(data_iter)  # Get a batch of images
        axes[i, 0].set_title(title, fontsize=14)
        for j in range(5):
            axes[i, j].imshow(images[j][0].numpy(), cmap="gray")
            axes[i, j].axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_loader, val_loader, test_loader = mnist_loader()
    visualize_dataset([train_loader, val_loader, test_loader])