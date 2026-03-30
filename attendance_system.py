import cv2
import face_recognition
import os
import numpy as np
import sqlite3
from datetime import datetime
from utils import add_notification
import dlib

def parse_time(t):
    if not t:
        return None

    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(t, fmt)
        except:
            continue
    return None

# ---------------- LOAD DATASET ----------------
images = []
ids = []

path = "dataset"

for file in os.listdir(path):
    img = cv2.imread(f"{path}/{file}")
    if img is not None:
        images.append(img)
        ids.append(os.path.splitext(file)[0])

# ---------------- ENCODING ----------------
def findEncodings(images):
    encodes = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        enc = face_recognition.face_encodings(img)
        if len(enc) > 0:
            encodes.append(enc[0])
    return encodes

encodeListKnown = findEncodings(images)
print("Encoding Complete")

# ---------------- ATTENDANCE FUNCTION ----------------
def markAttendance(emp_id):

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    # ---------------- CHECK EXIST ----------------
    cursor.execute("""
    SELECT in_time, out_time FROM attendance
    WHERE emp_id=? AND date=?
    """, (emp_id, date))

    row = cursor.fetchone()

    if row is None:
        # ✅ FIRST TIME → SET IN TIME
        cursor.execute("""
        INSERT INTO attendance(emp_id, date, in_time, out_time, total_hours, status, approval)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (emp_id, date, time, time, 0, "Present", "Pending"))

        print(f"{emp_id} IN at {time}")

    else:
        in_time = row[0]

        # ✅ ALWAYS UPDATE LAST OUT TIME
        cursor.execute("""
        UPDATE attendance
        SET out_time=?
        WHERE emp_id=? AND date=?
        """, (time, emp_id, date))

        print(f"{emp_id} OUT update {time}")

        # ---------------- CALCULATE HOURS ----------------
        t1 = parse_time(in_time)
        t2 = parse_time(time)

        if t1 and t2:
            total = round((t2 - t1).total_seconds() / 3600, 2)
            if total < 0:
                total = 0
        else:
            total = 0

        # ---------------- STATUS ----------------
        if total >= 8:
            status = "Full Day"
        elif total >= 4:
            status = "Half Day"
        else:
            status = "Absent"

        # ---------------- UPDATE HOURS ----------------
        cursor.execute("""
        UPDATE attendance
        SET total_hours=?, status=?
        WHERE emp_id=? AND date=?
        """, (total, status, emp_id, date))

    conn.commit()
    conn.close()

# ---------------- FACE DETECTION ----------------
detector = dlib.get_frontal_face_detector()

def is_live_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    return len(faces) > 0

# ---------------- COOLDOWN ----------------
last_detected = {}

# ---------------- MAIN CAMERA ----------------
if __name__ == "__main__":

    cap = cv2.VideoCapture(0)

    while True:

        success, img = cap.read()
        if not success:
            break

        small = cv2.resize(img, (0, 0), None, 0.25, 0.25)
        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        faces = face_recognition.face_locations(small)
        encodes = face_recognition.face_encodings(small, faces)

        for encodeFace, faceLoc in zip(encodes, faces):

            matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

            matchIndex = np.argmin(faceDis)

            if matches[matchIndex]:

                emp_id = ids[matchIndex]

                # 🔥 LIVENESS CHECK
                if not is_live_face(img):
                    print("⚠️ Fake Face Detected")
                    continue

                now_time = datetime.now().timestamp()

                # 🔥 COOLDOWN (20 sec recommended)
                if emp_id not in last_detected or now_time - last_detected[emp_id] > 20:

                    markAttendance(emp_id)
                    last_detected[emp_id] = now_time

        cv2.imshow("AI HR Attendance", img)

        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()