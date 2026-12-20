# MNIST Digit Recognizer 6️⃣

**ENGR-126 Midterm 1: Teaching a Neural Network to Read Handwriting.**

A small neural network that learns to recognize handwritten digits (0-9) from the MNIST dataset. You watch it learn through a live training dashboard, then test it on a phone photo of your own handwriting **without retraining**.

## How it works

1. **Train** a fully connected neural network on MNIST (60,000 handwritten digits)
2. **Watch it learn** on a live Matplotlib dashboard while training runs
3. **Test on your own handwriting**: photograph a digit with your phone, and the program cleans up the photo (OpenCV and Pillow) so it looks like an MNIST image, then the trained network predicts the digit

## The network

A fully connected network with layers **784 -> 128 -> 64 -> 10**:

| Layer | Size | Meaning |
|-------|------|---------|
| Input | 784 | A 28x28 grayscale image, flattened |
| Hidden 1 | 128 | Learns simple strokes and shapes |
| Hidden 2 | 64 | Combines them into digit parts |
| Output | 10 | One score per digit, 0 to 9 |

Built with PyTorch and runs on the CPU, so no GPU is needed.

## Requirements

- Python 3.x
- Packages in `requirements.txt`: torch, torchvision, numpy, matplotlib, opencv-python, pillow
- Internet access the first time, to install packages and download MNIST

## Setup

```
pip install -r requirements.txt
```

## Running

In PyCharm: right-click the main script and choose **Run**. Or from a terminal:

```
python <your_script_name>.py
```

The first run downloads MNIST automatically (via torchvision).

## Testing on your own handwriting

1. Write a single digit in dark ink on white paper, large and centered
2. Take a clear, well-lit photo with your phone
3. Move the photo to your laptop (email, Google Drive, Photos, etc.)
4. Point the program at the image file

Tips for good results: use a thick dark pen, plain white paper, even lighting, and no shadows. One digit per photo, filling most of the frame.

## Why preprocessing matters

MNIST digits are white on black, 28x28 pixels, and centered. A phone photo is none of those, so the program converts to grayscale, thresholds, inverts, crops to the digit, centers it, and resizes to 28x28 before the network sees it.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Wrong prediction on your photo | Retake it with a thicker pen, better light, and the digit centered |
| `No module named ...` | Run `pip install -r requirements.txt` in the interpreter PyCharm uses |
| MNIST won't download | Check your internet connection and try again |
