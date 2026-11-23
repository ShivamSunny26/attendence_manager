🎓 Smart ML Student Attendance System

A modern, fast, and lightweight Facial Recognition Attendance System built with Python.

This project utilizes OpenCV's Local Binary Patterns Histograms (LBPH) Face Recognizer and a beautiful Streamlit web interface to seamlessly register students, detect faces in real-time, and log attendance directly into automated monthly CSV reports.

✨ Features

Streamlit Web Dashboard: A modern UI for teachers/admins to view daily and monthly attendance analytics.

Live Face Enrollment: Register new students directly through the web app using your webcam. The AI model dynamically trains itself immediately after capturing snapshots.

Smart Duplication Prevention: The backend safely logs attendance into a monthly CSV file and ensures a student isn't marked present multiple times on the same day.

One-Click Exports: Download formatted monthly CSV attendance sheets directly from the dashboard.

🛠️ Tech Stack

Language: Python 3.9+

Frontend UI: Streamlit (streamlit)

Computer Vision & ML: OpenCV (opencv-python, opencv-contrib-python)

Data Management: Pandas (pandas), NumPy (numpy)

📂 Project Structure

Student-Attendance-System/
│
├── dataset/                        # Stores raw training images (auto-generated)
│   └── STU001_Jane_Doe/            # Example: Folders format -> ID_Name
│
├── models/                         # Stores trained ML data
│   ├── trainer.yml                 # The compiled LBPH model weights
│   ├── labels.pickle               # Maps integer IDs back to student names
│   └── haarcascade_...xml          # Downloaded OpenCV face detector
│
├── db/                             
│   └── exports/                    # Monthly attendance sheets
│       └── attendance_2026-06.csv  
│
├── src/                            # Core Logic Modules
│   ├── __init__.py
│   ├── csv_manager.py              # Handles reading/writing to CSVs safely
│   ├── encode_faces.py             # Logic for dataset compilation & model training
│   └── recognition.py              # Logic for live face matching
│
├── app.py                          # Main Streamlit Web Application
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation


🚀 Installation & Setup

1. Clone or Download the Project
Create a main folder for your project and place all the extracted files inside it.

2. Create a Virtual Environment (Optional but Recommended)

python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate


3. Install Dependencies
Install the zero-compiler stack using the requirements.txt file:

pip install -r requirements.txt


💻 How to Use

1. Launch the Application
Start the Streamlit local server from your terminal:

streamlit run app.py


The web interface will open automatically in your browser at http://localhost:8501.

2. Enroll a Student

Navigate to the ➕ Enroll New Student tab.

Enter a unique ID (e.g., STU001) and a Name.

Ensure your face is clearly visible and click Start Capturing Snapshots.

The system will capture 15 images and automatically train the AI model.

3. Take Attendance

Navigate to the 📷 Scan Live Attendance tab.

Toggle the webcam on.

Look at the camera. The system will detect your face, display your name and confidence score, and log your attendance.

A green toast notification will confirm the log.

4. View Reports

Navigate to the 📊 Monthly Logs Dashboard.

View real-time analytics, total scans today, and the raw history log.

Click Download Attendance CSV Spreadsheet to export the data.

⚠️ Troubleshooting

Camera Not Opening: Ensure no other applications (Zoom, Teams, etc.) are actively using your webcam. If the issue persists, check your browser's camera permissions.

Low Recognition Accuracy: LBPH models perform best when lighting conditions match the conditions during enrollment. Try re-enrolling the student under better, more uniform lighting.

ModuleNotFoundError: Ensure you are running the streamlit run app.py command from the root directory (Student-Attendance-System/), not from inside the src/ folder.

Designed for seamless classroom and office attendance management.