# Smart Student Attendance System

A Python-based attendance application that uses face detection and OpenCV's LBPH face recognizer, with a Streamlit interface for enrollment, attendance capture and report export.

## Features

- Register students and capture face samples through a webcam.
- Train/update the LBPH face-recognition model.
- Capture attendance from a live camera feed.
- Prevent duplicate attendance entries for the same student on the same day.
- Review attendance records and export monthly CSV reports.

## Technology

| Area | Technology |
|---|---|
| Language | Python |
| User interface | Streamlit |
| Computer vision | OpenCV, LBPH face recognizer |
| Data processing | Pandas, NumPy |
| Reporting | CSV |

## Application flow

```mermaid
flowchart TD
    A[Student enrollment] --> B[Capture face samples]
    B --> C[Train LBPH recognizer]
    C --> D[Live camera recognition]
    D --> E{Recognized student?}
    E -- Yes --> F[Check duplicate attendance]
    F --> G[Write attendance record]
    E -- No --> H[No attendance entry]
    G --> I[Monthly report and CSV export]
```

## Project structure

```text
.
├── app.py                 # Streamlit application
├── src/
│   ├── csv_manager.py     # Attendance CSV operations
│   ├── encode_faces.py    # Dataset processing and model training
│   └── recognition.py    # Face matching workflow
├── dataset/               # Locally captured training images
├── models/                # Locally generated model artifacts
└── db/exports/            # Generated attendance reports
```

Generated datasets, model weights and attendance records may contain personal information. Keep them out of public commits, restrict access to the machine storing them, obtain informed consent before collecting face data, and define a retention/deletion process appropriate to your use case. This project description does not imply that biometric data is encrypted or that the system is suitable for high-stakes attendance decisions.

## Setup

Requirements: Python 3.9+ and a working webcam. OpenCV's face recognizer requires the contrib package.

```bash
git clone https://github.com/ShivamSunny26/attendence_manager.git
cd attendence_manager

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application from the repository root:

```bash
streamlit run app.py
```

Streamlit normally opens the application at http://localhost:8501.

## Operational notes

- Use consistent lighting and camera positioning during enrollment and recognition.
- Recognition confidence is not proof of identity; review false matches and missed detections.
- Test duplicate prevention and CSV export with a non-sensitive sample dataset before using real records.
- Do not commit real student images, generated model files, credentials or attendance exports.

## Author

**Shivam Kumar** · [GitHub](https://github.com/ShivamSunny26)
