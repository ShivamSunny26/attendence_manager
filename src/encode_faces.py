import os
import pickle
import cv2
import numpy as np
import urllib.request

DATASET_DIR = "dataset"
MODELS_DIR  = "models"
TRAINER_PATH= os.path.join(MODELS_DIR, "trainer.yml")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.pickle")
CASCADE_PATH= os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")


def download_cascade_if_missing():
    """Downloads the OpenCV Haar Cascade face detector if it isn't already present."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    if not os.path.exists(CASCADE_PATH):
        print("[INFO] Downloading face detector model...")
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        try:
            urllib.request.urlretrieve(url, CASCADE_PATH)
        except Exception as e:
            print(f"[ERROR] Failed to download face detector: {e}")

def train_model():
    """
    Reads images from dataset/, extracts face regions, assigns integer labels,
    and trains an OpenCV LBPH Face Recognizer model.
    """

    download_cascade_if_missing()
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset directory '{DATASET_DIR}' not found.")
        return False
    

    # Initialize Face Detector and LBPH Recognizer
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces = []
    labels = []

    # We will map unique stdent folder names to integer IDs
    label_map = {}
    current_id = 0

    print("[INFO] Processing dataset images...")

    for folder_name in os.listdir(DATASET_DIR):
        folder_path = os.path.join(DATASET_DIR, folder_name)
        if not os.path.isdir(folder_path):
            continue
        
        # Parse Student details
        parts = folder_name.split("_")
        if len(parts) < 2:
            print(f"[WARNING] skipping folder '{folder_name}'. Must match 'ID_Name' format.")
            continue
            
        student_id_str = parts[0]
        student_name = " ".join(parts[1:])

        # Map string ID to an integer for training
        if folder_name not in label_map:
            label_map[current_id] = {
                "student_id": student_id_str,
                "name": student_name
            }
            assigned_label = current_id
            current_id += 1

        else:
            assigned_label = [k for k, v in label_map.items() if v["student_id"] == student_id_str][0]

        print(f"[INFO] Training on: {student_name} (Int Lable ID: {assigned_label})")

        for img_name in os.listdir(folder_path):
            if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            img_path = os.path.join(folder_path, img_name)

            # Read image in grayscale (required for LBPH)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if gray is None:
                continue
            # Detect faces
            detected_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))

            for (x, y, w, h) in detected_faces:
                faces.append(gray[y:y+h, x:x+w])
                labels.append(assigned_label)
        

    if len(faces) == 0:
        print("[WARNING] No valid training gaces found in your dataset directory.")
        return False
    
    # Train the recognizer
    print("[INFO] Compiling and training AI enging...")
    recognizer.train(faces, np.array(labels))

    # Save the trained model configuration file
    recognizer.write(TRAINER_PATH)

    # Save the lable mapping pickle ffile
    with open(LABELS_PATH, "wb") as f:
        f.write(pickle.dumps(label_map))

    print(f"[SUCCESS] ML model trained and saved to '{TRAINER_PATH}")

    return True

if __name__ == "__main__":
    train_model()