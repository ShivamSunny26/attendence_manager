import pandas as pd
import os
from datetime import datetime

# Define the directory where monthly CSVs will be saved
EXPORT_DIR = "db/exports/"

def get_monthly_filename():
    """Generates the filename based on the current year and month."""
    current_month_year = datetime.now().strftime("%Y-%m")
    return os.path.join(EXPORT_DIR, f"attendance_{current_month_year}.csv")

def initialize_csv(filepath):
    """Creates a new CSV with headers if it doesn' exist."""
    os.makedirs(EXPORT_DIR, exist_ok=True)

    if not os.path.exists(filepath):
        df = pd.DataFrame(columns=['Date', 'Student_ID', "Name"])
        df.to_csv(filepath, index=False)
        print(f"Created new monthly record: {filepath}")

def mark_attendance(student_id, name):
    """
    Marks attendance for a student.
    Prevents duplicates for the same student on the same day.
    """
    filepath = get_monthly_filename()
    initialize_csv(filepath)

    now = datetime.now()
    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    # Read the existing monthly CSV
    df = pd.read_csv(filepath)

    # Check if the student is already marked present TODAY
    already_present = df[(df['Date'] == current_date) & (df['Student_ID'] == student_id)]

    if not already_present.empty:
        return False
    
    new_record = pd.DataFrame([{
        "Date":     current_date,
        "Time":     current_time,
        "Student_ID":   student_id,
        "Name":     name
    }])

    # Concatenate and save back to the CSV
    df = pd.concat([df, new_record], ignore_index=True)
    df.to_csv(filepath, index=False)

    return True # Indicates attendance was successfully logged


def get_monthly_data():
    """Reads the current month's attendance data for the GUI."""
    filepath = get_monthly_filename()
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    return pd.DataFrame(columns=["Date","Time","Student_ID","Name"])

if __name__ == "__main__":
    print("Testing CSV Manager...")
    mark_attendance("STU001", "Alice Smith")
    print(get_monthly_data())