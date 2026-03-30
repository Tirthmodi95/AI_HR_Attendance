import cv2
import os
import sqlite3

if not os.path.exists("dataset"):
    os.makedirs("dataset")

emp_id = input("Employee ID: ")
name = input("Employee Name: ")

shift_start = input("Shift Start Time (HH:MM): ")
shift_end = input("Shift End Time (HH:MM): ")
work_hours = input("Working Hours: ")

conn = sqlite3.connect("database/attendance.db")
cursor = conn.cursor()

cursor.execute(
"INSERT INTO employees VALUES (?,?,?,?,?)",
(emp_id,name,shift_start,shift_end,work_hours)
)

conn.commit()
conn.close()

cap = cv2.VideoCapture(0)

print("Press S to capture image")

while True:

    ret,frame = cap.read()

    cv2.imshow("Register Employee",frame)

    if cv2.waitKey(1) & 0xFF == ord('s'):

        path = f"dataset/{emp_id}.jpg"
        cv2.imwrite(path,frame)

        print("Image saved:",path)
        break

cap.release()
cv2.destroyAllWindows()