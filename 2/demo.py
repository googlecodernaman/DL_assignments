"""
Demo script to test the trained facial recognition model
"""

import cv2
import numpy as np
from facial_recognition_system import FacialRecognitionSystem

def webcam_demo():
    """Real-time webcam demo (optional)"""
    # Initialize system and load model
    fr_system = FacialRecognitionSystem()
    
    try:
        fr_system.load_model('george_bush_classifier.h5')
    except:
        print("Model not found! Please train the model first by running facial_recognition_system.py")
        return
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Could not open webcam")
        return
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces using Haar cascade
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        # Process each detected face
        for (x, y, w, h) in faces:
            # Extract face
            face = gray[y:y+h, x:x+w]
            
            # Preprocess for model
            face_resized = cv2.resize(face, fr_system.img_size)
            face_normalized = face_resized.astype('float32') / 255.0
            face_batch = face_normalized.reshape(1, *fr_system.img_size, 1)
            
            # Predict
            prediction = fr_system.model.predict(face_batch)[0][0]
            
            if prediction > 0.5:
                label = f"{fr_system.target_person}: {prediction:.2f}"
                color = (0, 255, 0)  # Green
            else:
                label = f"Others: {1-prediction:.2f}"
                color = (0, 0, 255)  # Red
            
            # Draw rectangle and label
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Display frame
        cv2.imshow('Facial Recognition Demo', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def test_image_prediction():
    """Test prediction on sample images"""
    fr_system = FacialRecognitionSystem()
    
    try:
        fr_system.load_model('george_bush_classifier.h5')
        print("Model loaded successfully!")
        print("You can now test with your own images using:")
        print("result = fr_system.predict_single_image('path_to_your_image.jpg')")
        print("print(result)")
    except:
        print("Model not found! Please train the model first.")

if __name__ == "__main__":
    print("Choose demo mode:")
    print("1. Test image prediction")
    print("2. Webcam demo (requires webcam)")
    
    choice = input("Enter choice (1 or 2): ")
    
    if choice == "1":
        test_image_prediction()
    elif choice == "2":
        webcam_demo()
    else:
        print("Invalid choice")
