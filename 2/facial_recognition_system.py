"""
Facial Recognition Binary Classification System
Dataset: LFW (Labeled Faces in the Wild)
Task: Classify "George_W_Bush" vs "Others"
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class FacialRecognitionSystem:
    def __init__(self, target_person="George_W_Bush", img_size=(64, 64)):
        self.target_person = target_person
        self.img_size = img_size
        self.model = None
        
    def load_and_prepare_data(self, n_target=100, n_others=200):
        """Load LFW dataset and prepare for binary classification"""
        print("Loading LFW dataset...")
        
        # Fetch LFW dataset
        lfw_people = fetch_lfw_people(min_faces_per_person=20, resize=0.4)
        
        # Get target person index
        try:
            target_idx = list(lfw_people.target_names).index(self.target_person)
        except ValueError:
            print(f"Person '{self.target_person}' not found. Available people:")
            for i, name in enumerate(lfw_people.target_names[:10]):
                print(f"  {name}")
            return None
        
        # Extract images
        target_images = lfw_people.images[lfw_people.target == target_idx]
        other_images = lfw_people.images[lfw_people.target != target_idx]
        
        print(f"Found {len(target_images)} images of {self.target_person}")
        print(f"Found {len(other_images)} images of others")
        
        # Sample images
        np.random.seed(42)
        target_sample = target_images[:min(n_target, len(target_images))]
        other_sample = other_images[np.random.choice(len(other_images), 
                                                   min(n_others, len(other_images)), 
                                                   replace=False)]
        
        # Prepare labels (1 for target person, 0 for others)
        target_labels = np.ones(len(target_sample))
        other_labels = np.zeros(len(other_sample))
        
        # Combine data
        X = np.concatenate([target_sample, other_sample])
        y = np.concatenate([target_labels, other_labels])
        
        # Resize images
        X_resized = np.array([cv2.resize(img, self.img_size) for img in X])
        
        # Normalize pixel values
        X_resized = X_resized.astype('float32') / 255.0
        
        # Add channel dimension for CNN
        X_resized = X_resized.reshape(X_resized.shape[0], *self.img_size, 1)
        
        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X_resized, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {len(X_train)} images")
        print(f"Test set: {len(X_test)} images")
        print(f"Target person in train: {int(y_train.sum())}")
        print(f"Target person in test: {int(y_test.sum())}")
        
        return X_train, X_test, y_train, y_test
    
    def build_model(self):
        """Build CNN model for binary classification"""
        model = keras.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 1)),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Flatten and dense layers
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train_model(self, X_train, y_train, X_test, y_test, epochs=20):
        """Train the CNN model"""
        if self.model is None:
            self.build_model()
        
        print("\nTraining model...")
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.2, patience=3, min_lr=0.0001
        )
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            batch_size=32,
            epochs=epochs,
            validation_data=(X_test, y_test),
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        if self.model is None:
            print("Model not trained yet!")
            return
        
        # Predictions
        y_pred_prob = self.model.predict(X_test)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        # Metrics
        print("\n=== MODEL EVALUATION ===")
        print(f"Test Accuracy: {self.model.evaluate(X_test, y_test, verbose=0)[1]:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                  target_names=['Others', self.target_person]))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        return y_pred, y_pred_prob
    
    def plot_training_history(self, history):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_predictions(self, X_test, y_test, y_pred, y_pred_prob, n_samples=8):
        """Plot sample predictions"""
        indices = np.random.choice(len(X_test), n_samples, replace=False)
        
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        axes = axes.flatten()
        
        for i, idx in enumerate(indices):
            img = X_test[idx].squeeze()
            true_label = int(y_test[idx])
            pred_label = int(y_pred[idx])
            confidence = y_pred_prob[idx][0]
            
            axes[i].imshow(img, cmap='gray')
            axes[i].axis('off')
            
            true_name = self.target_person if true_label == 1 else "Others"
            pred_name = self.target_person if pred_label == 1 else "Others"
            color = 'green' if true_label == pred_label else 'red'
            
            axes[i].set_title(f'True: {true_name}\nPred: {pred_name}\nConf: {confidence:.2f}', 
                            color=color, fontsize=10)
        
        plt.tight_layout()
        plt.savefig('sample_predictions.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath='facial_recognition_model.h5'):
        """Save trained model"""
        if self.model:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='facial_recognition_model.h5'):
        """Load pre-trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def predict_single_image(self, image_path):
        """Predict on a single image"""
        if self.model is None:
            print("Model not loaded!")
            return None
        
        # Load and preprocess image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Could not load image: {image_path}")
            return None
        
        img_resized = cv2.resize(img, self.img_size)
        img_normalized = img_resized.astype('float32') / 255.0
        img_batch = img_normalized.reshape(1, *self.img_size, 1)
        
        # Predict
        prediction = self.model.predict(img_batch)[0][0]
        
        if prediction > 0.5:
            result = f"{self.target_person} (confidence: {prediction:.2f})"
        else:
            result = f"Others (confidence: {1-prediction:.2f})"
        
        return result

def main():
    """Main function to run the facial recognition system"""
    print("🔍 Facial Recognition Binary Classification System")
    print("=" * 50)
    
    # Initialize system
    fr_system = FacialRecognitionSystem(target_person="George_W_Bush", img_size=(64, 64))
    
    # Load and prepare data
    data = fr_system.load_and_prepare_data(n_target=80, n_others=160)
    if data is None:
        return
    
    X_train, X_test, y_train, y_test = data
    
    # Build and train model
    fr_system.build_model()
    print(f"\nModel Architecture:")
    fr_system.model.summary()
    
    # Train model
    history = fr_system.train_model(X_train, y_train, X_test, y_test, epochs=15)
    
    # Evaluate model
    y_pred, y_pred_prob = fr_system.evaluate_model(X_test, y_test)
    
    # Plot results
    fr_system.plot_training_history(history)
    fr_system.plot_predictions(X_test, y_test, y_pred, y_pred_prob)
    
    # Save model
    fr_system.save_model('george_bush_classifier.h5')
    
    print("\n✅ Training completed!")
    print("📊 Check the generated plots: training_history.png and sample_predictions.png")

if __name__ == "__main__":
    main()
