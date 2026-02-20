from matplotlib import pyplot as plt

with open("results/log_federated_mnist_10_2_2") as f:   
    fed = f.readlines()
with open("results/log_baseline_mnist_10") as f:    
    base = f.readlines()

fed_train = [float(line.split(" ")[4].strip(",")) for line in fed if "Train" in line]
fed_val = [float(line.split(" ")[7].strip(",")) for line in fed if "Train" in line]
base_train = [float(line.split(" ")[4].strip(",")) for line in base if "Train" in line]
base_val = [float(line.split(" ")[7].strip(",")) for line in base if "Train" in line]

epochs = range(1, 11)

# print(f"fed_train: {len(fed_train)}")
# print(f"fed_val: {len(fed_val)}")
# print(f"base_train: {len(base_train)}")
# print(f"base_val: {len(base_val)}")
# print(f"epochs: {len(epochs)}")

fed_train = fed_train[:len(epochs)]
fed_val = fed_val[:len(epochs)]
base_train = base_train[:len(epochs)]
base_val = base_val[:len(epochs)]

# Plot Federated Learning losses
plt.figure()
plt.plot(epochs, fed_train, 'g', label='Training loss')
plt.plot(epochs, fed_val, 'b', label='Validation loss')
plt.title('Federated Learning Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.ylim([0, 1])
plt.grid(True)

# Plot Baseline losses
plt.figure()
plt.plot(epochs, base_train, 'g', label='Training loss')
plt.plot(epochs, base_val, 'b', label='Validation loss')
plt.title('Baseline Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.ylim([0, 1])
plt.grid(True)

plt.show()