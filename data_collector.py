import cv2
import os
import time

# --- CONFIGURATION ---
HAAR_CASCADE_PATH = 'haarcascade_frontalface_default.xml'
DATASET_DIR = 'dataset'
IMG_WIDTH, IMG_HEIGHT = 48, 48
CAPTURE_INTERVAL = 0.5
# --- END CONFIGURATION ---

try:
    face_cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
except Exception as e:
    print(f"Error loading cascade file: {e}")
    print(f"Please make sure '{HAAR_CASCADE_PATH}' is in the same folder as the script.")
    exit()

# NEW: Added 'surprised' to the list of options
valid_emotions = ['happy', 'neutral', 'angry', 'surprised']
prompt = f"Enter the emotion to capture ({', '.join(valid_emotions)}): "
emotion_name = input(prompt).lower()

if emotion_name not in valid_emotions:
    print("Invalid emotion. Please enter one of the following:", valid_emotions)
    exit()

save_path = os.path.join(DATASET_DIR, emotion_name)
if not os.path.exists(save_path):
    print(f"Directory '{save_path}' not found. Creating it now.")
    os.makedirs(save_path)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

img_count = 0
last_capture_time = time.time()

print(f"\nStarting capture for emotion: '{emotion_name}'.")
print("Look at the camera and express the emotion. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        current_time = time.time()
        if current_time - last_capture_time >= CAPTURE_INTERVAL:
            face_roi = gray[y:y+h, x:x+w]
            resized_face = cv2.resize(face_roi, (IMG_WIDTH, IMG_HEIGHT))
            img_name = os.path.join(save_path, f"{emotion_name}_{img_count}.jpg")
            cv2.imwrite(img_name, resized_face)
            print(f"Saved {img_name}")
            img_count += 1
            last_capture_time = current_time

    cv2.imshow('Image Collector - Press "q" to quit', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nFinished. Collected {img_count} images for '{emotion_name}'.")
