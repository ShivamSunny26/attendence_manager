import os
import cv2
import pickle
from src.csv_manager import mark_attendance

MODELS_DIR      =   "models"
TRAINER_PATH    =   os.path.join(MODELS_DIR, "trainer.yml")
LABELS_PATH     =   os.path.join(MODELS_DIR, "labels.pickle")
CASCADE_PATH    =   os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")


class FaceRecognizerEngine:
    def __init__(self):
        self.is_loaded = False
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.label_map = {}

        if os.path.exists(TRAINER_PATH) and os.path.exists(LABELS_PATH):
            try:
                self.recognizer.read(TRAINER_PATH)
                with open(LABELS_PATH, "rb") as f:
                    self.label_map = pickle.load(f)
                self.is_loaded = True
                print("[INFO] Face Recognition engine loaded successfully!")
            except Exception as e:
                print(f"[ERROR] Could not load recognizer files: {e}")

    
    def recognize_faces_in_frame(self, frame):
        """
        Processes a single BGR frame, detects faces, predicts identity,
        and logs attendance if a high-confidence match occurs.
        """

        if not self.is_loaded:
            return frame, []
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100))

        recognized_students = []

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]

            label_id, confidence = self.recognizer.predict(face_roi)

            if confidence < 75:
                student_info = self.label_map.get(label_id)
                if student_info:
                    student_id = student_info["student_id"]
                    name = student_info["name"]

                    # Mark attendance in our monthly CSV
                    success = mark_attendance(student_id, name)

                    # Store display information 
                    text = f"{name} ({int(confidence)})"
                    color = (0, 255, 0) # Green for present

                    if success: 
                        recognized_students.append(f"Marked: {name}")
            else:
                text = "Unknown"
                color = (0, 0, 255) # Red for unknown

                    
            cv2.rectangle(frame, (x, y), (x+2, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        return frame, recognized_students