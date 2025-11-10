# Facial Recognition Binary Classification System

A complete facial recognition system using OpenCV and TensorFlow for binary classification on the LFW dataset.

## Features
- Binary classification: "George W. Bush" vs "Others"
- CNN-based deep learning model
- Real-time webcam demo
- Training visualization and evaluation metrics
- Easy to extend for other people/datasets

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the main training script:
```bash
python facial_recognition_system.py
```

3. Test the trained model:
```bash
python demo.py
```

## Project Structure
```
DL2/
├── facial_recognition_system.py  # Main training script
├── demo.py                      # Demo and testing script
├── requirements.txt             # Dependencies
├── george_bush_classifier.h5    # Trained model (generated)
├── training_history.png         # Training plots (generated)
└── sample_predictions.png       # Prediction examples (generated)
```

## How it Works

1. **Data Loading**: Downloads LFW dataset using sklearn
2. **Preprocessing**: Resizes images to 64x64, normalizes pixel values
3. **Model Architecture**: CNN with 3 conv blocks + dense layers
4. **Training**: Binary classification with early stopping
5. **Evaluation**: Accuracy, precision, recall, confusion matrix

## Model Architecture
- Conv2D (32) → MaxPool → BatchNorm
- Conv2D (64) → MaxPool → BatchNorm  
- Conv2D (128) → MaxPool → BatchNorm
- Flatten → Dropout → Dense(512) → Dense(256) → Dense(1)

## Expected Results
- Training accuracy: ~95%
- Test accuracy: ~85-90%
- Fast inference for real-time detection

## Usage Examples

### Train the model:
```python
from facial_recognition_system import FacialRecognitionSystem

# Initialize and train
fr_system = FacialRecognitionSystem()
data = fr_system.load_and_prepare_data()
fr_system.build_model()
history = fr_system.train_model(*data)
fr_system.save_model()
```

### Test single image:
```python
fr_system.load_model('george_bush_classifier.h5')
result = fr_system.predict_single_image('test_image.jpg')
print(result)
```

## Assignment Notes
- Uses LFW dataset (automatically downloaded)
- Binary classification setup
- Complete evaluation metrics
- Visualization of results
- Ready for submission/demonstration
