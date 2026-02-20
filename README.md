# Federated Learning vs. Centralized Baseline on MNIST

The project explores and compares the performance of a Federated Learning approach against a standard Centralized Baseline model using the MNIST dataset.

## 📌 Project Structure

- **`src/train_baseline.py`**: Implementation of a traditional, centralized neural network training loop on the entire dataset.
- **`src/train_federated.py`**: Simulation of a federated learning environment, including local client training and global weight aggregation at the server level.
- **`docs/`**: Contains the reference paper and my presentation slides.

## 🚀 Getting Started

### Prerequisites
Clone the repository and install the required dependencies:

```bash
git clone [https://github.com/hosseindamavandi/federated-learning-mnist.git](https://github.com/hosseindamavandi/federated-learning-mnist.git)
cd federated-learning-mnist
pip install -r requirements.txt

```

### Execution

To run the centralized baseline model:

```bash
python src/train_baseline.py

```

To run the federated learning simulation:

```bash
python src/train_federated.py

```

## 🤝 Acknowledgments

* Reference Paper: [Federated Learning: Challenges, Methods, and Future Directions](https://ieeexplore.ieee.org/document/9084352)