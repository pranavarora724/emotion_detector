import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- CONFIGURATION ---
DATASET_DIR = 'dataset'
HAAR_CASCADE_PATH = 'haarcascade_frontalface_default.xml'
IMG_HEIGHT, IMG_WIDTH = 48, 48
BATCH_SIZE = 32
EPOCHS = 20
# --- END CONFIGURATION ---

# Train the Model ---
def train_emotion_model():
    if not os.path.exists(DATASET_DIR) or not any(os.scandir(DATASET_DIR)):
        print(f"Error: Dataset directory '{DATASET_DIR}' is empty or does not exist.")
        print("Please run 'data_collector.py' first to collect images.")
        return None, None

    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    train_generator = datagen.flow_from_directory(
        DATASET_DIR, target_size=(IMG_HEIGHT, IMG_WIDTH), color_mode='grayscale',
        batch_size=BATCH_SIZE, class_mode='categorical', subset='training'
    )
    validation_generator = datagen.flow_from_directory(
        DATASET_DIR, target_size=(IMG_HEIGHT, IMG_WIDTH), color_mode='grayscale',
        batch_size=BATCH_SIZE, class_mode='categorical', subset='validation'
    )
    
    if train_generator.n == 0:
        print("No training images found. Please collect more data.")
        return None, None

    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(train_generator.num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print("\n--- Starting Model Training ---")
    model.fit(
        train_generator,
        steps_per_epoch=max(1, train_generator.samples // BATCH_SIZE),
        validation_data=validation_generator,
        validation_steps=max(1, validation_generator.samples // BATCH_SIZE),
        epochs=EPOCHS
    )
    print("--- Model Training Finished ---\n")
    
    class_labels = list(train_generator.class_indices.keys())
    return model, class_labels

# Real-Time Detection ---
def start_real_time_detection(model, class_labels):
    if model is None:
        print("Model is not available. Exiting.")
        return

    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    cap = cv2.VideoCapture(0)

    # NEW: Initialize a dictionary to store counts of each emotion
    emotion_counts = {label: 0 for label in class_labels}

    print('--- Starting Real-Time Emotion Detection ---')
    print('Press "q" to quit.')

    while True:
        ret, frame = cap.read()
        if not ret: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            resized_face = cv2.resize(face_roi, (IMG_WIDTH, IMG_HEIGHT))
            normalized_face = resized_face / 255.0
            reshaped_face = np.reshape(normalized_face, (1, IMG_HEIGHT, IMG_WIDTH, 1))
            
            prediction = model.predict(reshaped_face, verbose=0)
            emotion_index = np.argmax(prediction)
            emotion_label = class_labels[emotion_index]

            # NEW: Increment the count for the detected emotion
            emotion_counts[emotion_label] += 1

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, emotion_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow('Emotion Detector - Press "q" to quit', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # NEW: Function to print the final statistics
    print_statistics(emotion_counts)

# calculate and print session statistics
def print_statistics(counts):
    """Calculates and prints the percentage of time each emotion was detected."""
    total_detections = sum(counts.values())
    
    print("\n--- Emotion Detection Session Statistics ---")
    if total_detections == 0:
        print("No faces were detected during this session.")
        return
        
    print(f"Total Detections: {total_detections}")
    print("------------------------------------------")
    
    for emotion, count in sorted(counts.items()):
        percentage = (count / total_detections) * 100
        # Using formatting to align the text for better readability
        print(f"{emotion.capitalize():<12}: {count} detections ({percentage:.2f}%)")
    print("------------------------------------------")


# --- Main Execution ---
if __name__ == "__main__":
    trained_model, labels = train_emotion_model()
    if trained_model:
        start_real_time_detection(trained_model, labels)
