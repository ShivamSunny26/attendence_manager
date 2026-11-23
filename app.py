import streamlit as st
import pandas as pd
import cv2
import os
import shutil
from datetime import datetime
from src.csv_manager import get_monthly_data, EXPORT_DIR
from src.encode_faces import train_model
from src.recognition import FaceRecognizerEngine

# Define local storage paths
DATASET_DIR = "dataset"
MODELS_DIR = "models"

# 1. Page Configuration & Aesthetic Setup
st.set_page_config(
    page_title="Smart Attendance System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling and card-like layouts
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Ensure essential directories exist on application boot
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# 2. Sidebar Navigation Layout
st.sidebar.image("https://img.icons8.com/clouds/200/student-registration.png", width=120)
st.sidebar.title("Navigation Panel")
choice = st.sidebar.radio(
    "Choose Feature:",
    ["📊 Monthly Logs Dashboard", "📷 Scan Live Attendance", "➕ Enroll New Student"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**System Status:** Active\n\n"
    "This system utilizes OpenCV's native LBPH face recognizer for lightning-fast training and recognition."
)

# ==========================================================
# FEATURE MODULE 1: MONTHLY LOGS DASHBOARD
# ==========================================================
if choice == "📊 Monthly Logs Dashboard":
    st.markdown("# 📊 Student Attendance Dashboard")
    st.write(f"Showing real-time records for **{datetime.now().strftime('%B %Y')}**")
    st.markdown("---")

    # Fetch the monthly pandas dataframe
    raw_data = get_monthly_data()
    
    # Defensive programming: If raw_data is a function object or callable due to assignment slip-ups, evaluate it.
    if callable(raw_data):
        df = raw_data()
    else:
        df = raw_data

    # Calculate active enrolled directories
    enrolled_count = len([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))])

    # Show structural analytics cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        today_str = datetime.now().strftime("%Y-%m-%d")
        today_scans = len(df[df['Date'] == today_str]) if (isinstance(df, pd.DataFrame) and not df.empty) else 0
        st.metric("Scans Logged Today", today_scans)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("Enrolled Student Profiles", enrolled_count)
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        unique_logged = df['Student_ID'].nunique() if (isinstance(df, pd.DataFrame) and not df.empty) else 0
        st.metric("Students Present This Month", unique_logged)
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("\n")
    st.markdown("### 📋 Monthly History Logs")

    if not isinstance(df, pd.DataFrame) or df.empty:
        st.info("No attendance has been recorded yet for this month. Go to 'Scan Live Attendance' to record entries!")
    else:
        # Display raw attendance data sorted chronologically
        sorted_df = df.sort_values(by=["Date", "Time"], ascending=False)
        st.dataframe(sorted_df, use_container_width=True)

        # Allow user to download CSV
        csv_bytes = sorted_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Attendance CSV Spreadsheet",
            data=csv_bytes,
            file_name=f"attendance_report_{datetime.now().strftime('%Y-%m')}.csv",
            mime="text/csv"
        )


# ==========================================================
# FEATURE MODULE 2: LIVE CAMERA SCANNER
# ==========================================================
elif choice == "📷 Scan Live Attendance":
    st.markdown("# 📷 Live Face Recognition Scanner")
    st.write("Enable the toggle below to activate your system camera. Place your face centered in the camera feed.")
    st.markdown("---")

    # Start up the Face Recognition ML engine
    engine = FaceRecognizerEngine()

    if not engine.is_loaded:
        st.warning(
            "⚠️ **Recognition Engine Offline:** No trained AI model found inside `/models`.\n\n"
            "Please register and enroll at least one student first to train the facial model!"
        )
    else:
        # State checkbox to safely start/stop camera stream
        run_camera = st.checkbox("Turn On Webcam", value=False)
        frame_placeholder = st.image([])

        if run_camera:
            camera = cv2.VideoCapture(0)
            
            if not camera.isOpened():
                st.error("Could not find an active camera device on your system.")
                run_camera = False

            while run_camera:
                ret, frame = camera.read()
                if not ret:
                    st.error("Webcam hardware disconnected or unavailable.")
                    break

                # Pass camera capture to OpenCV LBPH classifier logic
                processed_frame, recognized_logs = engine.recognize_faces_in_frame(frame)

                # Show visual confirmation popups in browser
                if recognized_logs:
                    for update in recognized_logs:
                        st.toast(f"Attendance Recorded! {update}", icon="✅")

                # Convert frame to standard format for Streamlit rendering
                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                frame_placeholder.image(frame_rgb, channels="RGB")

            # Safe cleanup release when unchecked
            camera.release()
            frame_placeholder.empty()
            st.success("Webcam stream shut down successfully.")


# ==========================================================
# FEATURE MODULE 3: STUDENT REGISTRATION
# ==========================================================
elif choice == "➕ Enroll New Student":
    st.markdown("# ➕ Student Enrollment & Registration")
    st.write("Register a new student below. The app will capture 15 snapshots of their face to train the AI engine.")
    st.markdown("---")

    with st.form("enrollment_form"):
        col_id, col_name = st.columns(2)
        with col_id:
            student_id = st.text_input("Enrollment ID (e.g. STU101)", placeholder="STU101").strip()
        with col_name:
            student_name = st.text_input("Student Name (e.g. Jane Doe)", placeholder="Jane Doe").strip()
        
        submitted = st.form_submit_button("Start Capturing Snapshots")

    if submitted:
        if not student_id or not student_name:
            st.error("Validation Error: Please make sure both Enrollment ID and Name are filled out.")
        else:
            # Setup directories cleanly
            safe_name = f"{student_id}_{student_name.replace(' ', '_')}"
            student_dir = os.path.join(DATASET_DIR, safe_name)

            # Clear out existing snapshots for this ID if re-registering
            if os.path.exists(student_dir):
                shutil.rmtree(student_dir)
            os.makedirs(student_dir, exist_ok=True)

            st.info("Attempting to connect to video feed. Please sit upright and look straight ahead...")
            
            # Start camera to capture 15 clean snapshots
            camera = cv2.VideoCapture(0)
            cascade_path = os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")
            
            # Defensive check: Ensure OpenCV detector model exists
            if not os.path.exists(cascade_path):
                # Import download mechanism dynamically to acquire Haar XML
                from src.encode_faces import download_cascade_if_missing
                download_cascade_if_missing()
                
            face_cascade = cv2.CascadeClassifier(cascade_path)

            count = 0
            image_placeholder = st.image([])
            progress_bar = st.progress(0)

            while count < 15:
                ret, frame = camera.read()
                if not ret:
                    st.error("Failed to read camera frame during capture sequence.")
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100))

                for (x, y, w, h) in faces:
                    # Crop out precise face region
                    face_roi = frame[y:y+h, x:x+w]
                    img_path = os.path.join(student_dir, f"face_{count}.jpg")
                    cv2.imwrite(img_path, face_roi)
                    count += 1

                    # Draw visualization rectangles
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, f"Capturing: {count}/15", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    break # Process one face per snapshot

                # Stream capturing frames to the web interface
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image_placeholder.image(frame_rgb)
                
                # Update visual progress indicator
                progress_bar.progress(int((count / 15) * 100))
                cv2.waitKey(100) # Quick break to allow diverse facial angles

            camera.release()
            image_placeholder.empty()

            if count >= 15:
                st.success(f"Success! Enrolled {student_name} and saved 15 raw training images inside `{student_dir}`.")
                
                # Perform dynamic real-time training of the LBPH algorithm
                with st.spinner("Compiling structural AI models..."):
                    training_complete = train_model()
                    if training_complete:
                        st.balloons()
                        st.success(f"AI Recognition engine trained successfully! {student_name} is now active.")
                    else:
                        st.error("An error occurred during AI training compilation.")