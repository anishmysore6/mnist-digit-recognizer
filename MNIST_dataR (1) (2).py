"""
================================================================================
 NEURAL NETWORK DIGIT READER  --  ENGR-126 Midterm Project
================================================================================
"""

import os
import sys

# ------------------------------------------------------------------------
# STEP 0: Check required packages
# ------------------------------------------------------------------------
MISSING = []
try:
    import numpy as np
except ImportError:
    MISSING.append("numpy")

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
except ImportError:
    MISSING.append("torch")

try:
    import torchvision
    from torchvision import datasets, transforms
except ImportError:
    MISSING.append("torchvision")

try:
    import matplotlib
    import matplotlib.pyplot as plt
except ImportError:
    MISSING.append("matplotlib")

try:
    from PIL import Image
except ImportError:
    MISSING.append("Pillow")

try:
    import cv2
except ImportError:
    MISSING.append("opencv-python")

if MISSING:
    print("=" * 60)
    print("MISSING REQUIRED PACKAGES")
    print(f"Install them with: python -m pip install {' '.join(MISSING)}")
    sys.exit(1)

MODEL_PATH = "digit_model.pt"
DEVICE = torch.device("cpu")


# ============================================================================
# PART 1: THE NEURAL NETWORK ARCHITECTURE
# ============================================================================
class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(28 * 28, 256)
        self.layer2 = nn.Linear(256, 128)
        self.layer3 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x


def print_architecture_explanation():
    print("\n" + "-" * 60)
    print("NETWORK ARCHITECTURE")
    print("-" * 60)
    print("""
    28x28 handwritten digit image (784 pixels)
                |
        Input layer (784 numbers)
                |
        Hidden layer 1 (256 neurons, ReLU)
                |
        Hidden layer 2 (128 neurons, ReLU)
                |
        Output layer (10 numbers -> digits 0-9)
    """)
    print("-" * 60 + "\n")


# ============================================================================
# PART 2: LOADING AND PREPARING THE MNIST DATA
# ============================================================================
def load_mnist_data(batch_size=64):
    print("Loading MNIST dataset...")
    train_transform = transforms.Compose([transforms.ToTensor()])
    test_transform = transforms.Compose([transforms.ToTensor()])

    try:
        train_data = datasets.MNIST(root="./mnist_data", train=True, download=True, transform=train_transform)
        test_data = datasets.MNIST(root="./mnist_data", train=False, download=True, transform=test_transform)
    except Exception as e:
        print(f"ERROR: Could not download/load MNIST dataset: {e}")
        sys.exit(1)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)
    return train_loader, test_loader, train_data, test_data


def show_sample_images(dataset, num_samples=8):
    fig, axes = plt.subplots(1, num_samples, figsize=(12, 2))
    for i in range(num_samples):
        image, label = dataset[i]
        axes[i].imshow(image.squeeze(), cmap="gray")
        axes[i].set_title(str(label))
        axes[i].axis("off")
    fig.suptitle("Sample MNIST training images")
    plt.show(block=False)
    plt.pause(2)
    plt.close(fig)


# ============================================================================
# PART 3: LIVE TRAINING VISUALIZATION
# ============================================================================
class LiveTrainingVisualizer:
    def __init__(self):
        plt.ion()
        self.fig, self.axes = plt.subplots(1, 3, figsize=(13, 4))
        self.loss_ax, self.acc_ax, self.example_ax = self.axes
        self.epochs_seen, self.losses, self.accuracies = [], [], []
        self.fig.suptitle("NEURAL NETWORK IS LEARNING", fontsize=14)
        plt.show(block=False)

    def update(self, epoch, loss, accuracy, example_image, actual, predicted):
        self.epochs_seen.append(epoch)
        self.losses.append(loss)
        self.accuracies.append(accuracy)

        self.loss_ax.clear()
        self.loss_ax.plot(self.epochs_seen, self.losses, "r-o")
        self.loss_ax.axhline(0.1, color="gray", linestyle="--", label="Target Loss (<0.1)")
        self.loss_ax.set_title("Training Loss")
        self.loss_ax.legend()

        self.acc_ax.clear()
        self.acc_ax.plot(self.epochs_seen, self.accuracies, "g-o")
        self.acc_ax.set_title("Test Accuracy (%)")

        self.example_ax.clear()
        self.example_ax.imshow(example_image.squeeze(), cmap="gray")
        result = "CORRECT" if actual == predicted else "WRONG"
        color = "green" if actual == predicted else "red"
        self.example_ax.set_title(f"Actual: {actual} Network: {predicted}\n{result}", color=color)
        self.example_ax.axis("off")

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.1)

    def close(self):
        plt.ioff()
        plt.close(self.fig)


# ============================================================================
# PART 4: TRAINING
# ============================================================================
def evaluate_accuracy(model, data_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    model.train()
    return 100.0 * correct / total


def train_model(epochs=12, batch_size=64):
    train_loader, test_loader, train_data, test_data = load_mnist_data(batch_size)
    show_sample_images(train_data)

    model = DigitNet().to(DEVICE)
    print_architecture_explanation()

    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    visualizer = LiveTrainingVisualizer()

    tracked_image, tracked_label = test_data[0]
    tracked_image_batch = tracked_image.unsqueeze(0)

    for epoch in range(1, epochs + 1):
        running_loss, num_batches = 0.0, 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / num_batches
        test_accuracy = evaluate_accuracy(model, test_loader)

        model.eval()
        with torch.no_grad():
            tracked_output = model(tracked_image_batch)
            tracked_prediction = torch.argmax(tracked_output, dim=1).item()
        model.train()

        print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {test_accuracy:.1f}%")
        visualizer.update(epoch, avg_loss, test_accuracy, tracked_image, tracked_label, tracked_prediction)

    visualizer.close()
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nModel saved to '{MODEL_PATH}' with final loss: {avg_loss:.4f}")
    return model


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: No saved model found at '{MODEL_PATH}'. Please train option 1 first.")
        return None
    model = DigitNet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


# ============================================================================
# PART 5: PREPROCESSING (GUARANTEED TO FIX COLORED PAPER & YELLOW LIGHTING)
# ============================================================================
def preprocess_photo(image_path):
    print("\n" + "-" * 60)
    print("PROCESSING YOUR PHOTO FOR MNIST FORMAT")
    print("-" * 60)

    # 1. Load image
    raw = cv2.imread(image_path)
    if raw is None:
        raise ValueError(f"Could not open image file: {image_path}")
    original_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

    # Convert to HSV color space (Paper color lives in Hue/Saturation; Ink is pure low Value)
    hsv = cv2.cvtColor(raw, cv2.COLOR_BGR_HSV if hasattr(cv2, 'COLOR_BGR_HSV') else cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]  # Extract Value (brightness) channel directly

    # 2. Lighting Correction on Brightness Channel
    background = cv2.medianBlur(v_channel, 51)
    lighting_corrected = cv2.divide(v_channel, background, scale=255)

    # 3. Invert so ink is white (255) and background is black (0)
    inverted = 255 - lighting_corrected

    # Otsu thresholding directly on the inverted contrast map
    _, thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Bridge disconnected thin lines using morphological CLOSING
    kernel_close = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)

    # Find contours for the complete digit
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No handwriting detected in this photo.")

    # Filter small specs, keep the main digit strokes
    min_area = 0.0002 * thresh.shape[0] * thresh.shape[1]
    real_contours = [c for c in contours if cv2.contourArea(c) > min_area]
    if not real_contours:
        raise ValueError("No handwriting detected.")

    boxes = [cv2.boundingRect(c) for c in real_contours]
    x = min(bx for bx, by, bw, bh in boxes)
    y = min(by for bx, by, bw, bh in boxes)
    x_end = max(bx + bw for bx, by, bw, bh in boxes)
    y_end = max(by + bh for bx, by, bw, bh in boxes)
    w, h = x_end - x, y_end - y

    digit_crop = thresh[y:y + h, x:x + w]

    # Create padded square canvas
    side = max(w, h)
    padding = int(side * 0.35)
    square_size = side + (2 * padding)
    isolated_cropped = np.zeros((square_size, square_size), dtype=np.uint8)

    offset_x = (square_size - w) // 2
    offset_y = (square_size - h) // 2
    isolated_cropped[offset_y:offset_y + h, offset_x:offset_x + w] = digit_crop

    # 4. Model-ready (28x28) - Make stroke thick for MNIST model
    kernel_dilate = np.ones((7, 7), np.uint8)
    thickened = cv2.dilate(isolated_cropped, kernel_dilate, iterations=2)

    resized = cv2.resize(thickened, (28, 28), interpolation=cv2.INTER_AREA)

    # Center of mass alignment
    moments = cv2.moments(resized)
    if moments['m00'] > 0:
        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
        shift_x = int(np.round(14 - cx))
        shift_y = int(np.round(14 - cy))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        resized = cv2.warpAffine(resized, M, (28, 28))

    model_ready_28x28 = cv2.GaussianBlur(resized, (3, 3), 0)

    # Convert to PyTorch Tensor
    processed_float = model_ready_28x28.astype("float32") / 255.0
    tensor = torch.from_numpy(processed_float).unsqueeze(0).unsqueeze(0).float()

    return original_rgb, lighting_corrected, isolated_cropped, model_ready_28x28, tensor


# ============================================================================
# PART 6: PREDICTION AND DISPLAY
# ============================================================================
def predict_and_display(model, original_rgb, lighting_corrected, isolated_cropped, model_ready, tensor):
    model.eval()
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1).squeeze().numpy()
    prediction = int(np.argmax(probabilities))

    print("\n" + "=" * 60)
    print(f"Network Prediction: {prediction}")
    print("=" * 60)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5))

    axes[0].imshow(original_rgb)
    axes[0].set_title("1. your photo", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(lighting_corrected, cmap="gray")
    axes[1].set_title("2. lighting corrected", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(isolated_cropped, cmap="gray")
    axes[2].set_title("3. isolated + cropped", fontsize=9)
    axes[2].axis("off")

    axes[3].imshow(model_ready, cmap="gray")
    axes[3].set_title(f"4. model-ready (28x28)\npredicted: {prediction}", fontsize=9)
    axes[3].axis("off")

    axes[4].bar(range(10), probabilities, color="mediumseagreen")
    axes[4].set_xticks(range(10))
    axes[4].set_ylim(0, 1.05)
    axes[4].set_xlabel("digit class", fontsize=9)
    axes[4].set_ylabel("confidence", fontsize=9)
    axes[4].set_title("output probabilities", fontsize=9)

    plt.tight_layout()
    plt.show()


def pick_photo_and_test(model):
    file_path = input("\nEnter photo file path: ").strip()
    if (file_path.startswith('"') and file_path.endswith('"')) or (
            file_path.startswith("'") and file_path.endswith("'")
    ):
        file_path = file_path[1:-1]

    if not file_path or not os.path.exists(file_path):
        print(f"ERROR: File not found at '{file_path}'.")
        return

    try:
        orig, light, iso, ready, tensor = preprocess_photo(file_path)
        predict_and_display(model, orig, light, iso, ready, tensor)
    except Exception as e:
        print(f"Error processing image: {e}")


# ============================================================================
# PART 7: MAIN MENU
# ============================================================================
def main():
    while True:
        print("\nMAIN MENU")
        print("  1. Train a new model")
        print("  2. Load existing model and test your own handwriting")
        print("  3. Quit")
        choice = input("Choose an option (1/2/3): ").strip()

        if choice == "1":
            train_model()
        elif choice == "2":
            model = load_model()
            if model is not None:
                while True:
                    pick_photo_and_test(model)
                    again = input("\nTest another photo? (y/n): ").strip().lower()
                    if again != "y":
                        break
        elif choice == "3":
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()
