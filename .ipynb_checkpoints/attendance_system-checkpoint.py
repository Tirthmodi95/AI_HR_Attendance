import cv2
import face_recognition
import os
import numpy as np
import sqlite3
from datetime import datetime

path = "dataset"

images = []
ids = []

for file in os.listdir(path):

    img = cv2.imread(f"{path}/{file}")

    if img is not None:
        images.append(img)
        ids.append(os.path.splitext(file)[0])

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


def markAttendance(emp_id):

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    now = datetime.now()

    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    cursor.execute(
        "SELECT * FROM attendance WHERE emp_id=? AND date=?",
        (emp_id, date)
    )

    record = cursor.fetchone()

    # -------- IN TIME --------
    if record is None:

        if now.strftime("%H:%M") > "09:15":
            status = "Late"
        else:
            status = "On Time"

        cursor.execute(
            "INSERT INTO attendance VALUES (?,?,?,?,?,?)",
            (emp_id, date, time, "", "", status)
        )

        print(emp_id, "IN TIME")

    # -------- OUT TIME --------
    else:

        if record[3] == "":

            in_time = datetime.strptime(record[2], "%H:%M:%S")

            diff = (now - in_time).seconds

            # allow OUT only after 5 minutes
            if diff > 300:

                total = diff / 3600

                if total < 4:
                    status = "Half Day"

                elif total >= 8:
                    status = "Full Day"

                else:
                    status = "Present"

                cursor.execute(
                    """UPDATE attendance
                       SET out_time=?, total_hours=?, status=?
                       WHERE emp_id=? AND date=?""",
                    (time, total, status, emp_id, date)
                )

                print(emp_id, "OUT TIME")

    conn.commit()
    conn.close()


cap = cv2.VideoCapture(0)

while True:

    success, img = cap.read()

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

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)

            cv2.putText(img, emp_id, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            markAttendance(emp_id)

    cv2.imshow("AI HR Attendance", img)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()