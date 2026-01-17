# Zombie Run Bot

An automated bot that uses YOLOv11 object detection to identify and click on money items in the Zombie Run game.(Survivor Idle Run)

## Features

- 🤖 **YOLOv11 Detection**: Uses a trained YOLOv11 model to detect money in real-time
- 🎯 **Precision Clicking**: Automatically clicks on detected money with 0.75+ confidence
- 📸 **Screenshot Capture**: Utility to capture game screenshots for training data
- 🔄 **Continuous Operation**: Runs in a background thread for smooth gameplay
- ⌨️ **Easy Control**: Press 'q' to stop the bot anytime

## Project Structure

```
Zombie Run Bot/
├── main.py                          # Main bot script with money detection
├── screenshots.py                   # Utility to capture training screenshots
├── dataset/                         # YOLOv11 formatted training dataset
│   └── ZombieRun.v3i.yolov11/      # Roboflow dataset
│       ├── train/                   # Training images and labels
│       ├── valid/                   # Validation images and labels
│       ├── test/                    # Test images and labels
│       └── data.yaml                # YOLO dataset configuration
├── best.pt                          # Trained YOLOv11 model weights
└── screenshots/                     # Captured screenshots (generated)
```

## Installation

### Prerequisites
- Python 3.10+
- Windows OS (for pyautogui/pydirectinput support)

### Setup

1. Clone or download the repository:
```bash
cd "Zombie Run Bot"
```

2. Create a virtual environment:
```bash
python -m venv env
env\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run the Money Detector Bot

```bash
python main.py
```

The bot will:
1. Load the trained YOLOv11 model (`best.pt`)
2. Continuously capture screenshots
3. Detect money with 0.75+ confidence
4. Click on detected money, or click in the center if no money is found
5. Print detection information to console
6. Stop when you press 'q'

### Capture Training Screenshots

To capture new screenshots for training data:

```bash
python screenshots.py
```

You'll be prompted to enter the interval (in seconds) between captures. Press `CTRL+C` to stop.

## Configuration

### Confidence Threshold
Modify the `confidence_threshold` variable in `main.py` to adjust detection sensitivity:
```python
confidence_threshold = 0.75  # Change this value (0.0 to 1.0)
```

### Screen Center Position
Adjust click positions in `main.py`:
```python
screenx_center = 1920 // 2  # Change if using different resolution
screeny_center = 1080 // 2
```

### Model Path
To use a different trained model, update the model path in `main.py`:
```python
model = YOLO('path/to/your/model.pt')
```

## Dependencies

- **pyautogui**: Screen automation and clicking
- **keyboard**: Keyboard input detection
- **Pillow**: Image processing
- **ultralytics**: YOLOv11 implementation
- **mouseinfo**: Mouse position utilities

## Dataset Information

The dataset was created using Roboflow and contains labeled screenshots of:
- Money items in the game

The dataset is formatted for YOLOv11 training with:
- **Classes**: 1 (money)
- **Train/Val/Test split**: Configured in `data.yaml`
- **Format**: YOLO format with .txt label files

> **⚠️ Note**: The current model is trained on a very small dataset (22 images total). The object detection accuracy can be significantly improved by:
> - Collecting more diverse training images
> - Capturing screenshots in different game states and lighting conditions
> - Including more variations of money appearances (different angles, sizes, positions)
> - Training for more epochs with a larger dataset
> 
> For production use, it's recommended to gather at least 100-500 annotated images for better performance.

## Training

### Using the Training Notebook

A Jupyter notebook is provided that contains a complete YOLOv11 training pipeline: `train_yolo11_object_detection_on_custom_dataset.ipynb`

Simply run through all cells in the notebook to:
1. Install required dependencies
2. Load the dataset from the `dataset/ZombieRun.v3i.yolov11/` folder
3. Train the YOLOv11 model
4. Validate and evaluate the model
5. Export the trained weights

### Training Directly with Python

Alternatively, you can train the model directly:

```python
from ultralytics import YOLO

# Load a pretrained model
model = YOLO('yolov11n.pt')

# Train the model using the provided dataset
results = model.train(
    data='dataset/ZombieRun.v3i.yolov11/data.yaml',
    epochs=100,
    imgsz=640,
    device=0  # GPU device, or use 'cpu'
)

# Save the best model
best_model = model.load('runs/detect/train/weights/best.pt')
best_model.save('best.pt')
```

### Dataset Format

The dataset was created and formatted using **Roboflow** in the YOLOv11 format. The dataset includes:
- **Train set**: 18 annotated images
- **Validation set**: 2 annotated images  
- **Test set**: 2 annotated images
- **Class**: Money (single class detection)

To add more training data:
1. Capture new screenshots using `screenshots.py`
2. Annotate them in Roboflow
3. Export in YOLOv11 format
4. Replace/add to the `dataset/ZombieRun.v3i.yolov11/` folder
5. Retrain the model

## Troubleshooting

### Model not found
Make sure `best.pt` is in the same directory as `main.py`, or update the model path in the code.

### pyautogui not detecting screen
Ensure you're running Python with the correct permissions and that your display is properly detected.

### Low detection accuracy
- Capture more training data using `screenshots.py`
- Retrain the model with the new data
- Lower the confidence threshold (but expect more false positives)

## Future Improvements

- [ ] Add GPU acceleration detection
- [ ] Support for multiple object types
- [ ] Web UI for configuration
- [ ] Model versioning and management
- [ ] Performance metrics and logging
- [ ] Support for different screen resolutions

## License

This project uses a YOLOv11 model trained on custom game data.

## Author

Created for Zombie Run game automation
