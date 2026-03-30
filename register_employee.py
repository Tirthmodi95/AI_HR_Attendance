import cv2
import sqlite3

emp_id = input("Employee ID: ")
name = input("Employee Name: ")
shift_start = input("Shift Start Time (HH:MM): ")
shift_end = input("Shift End Time (HH:MM): ")
working_hours = input("Working Hours: ")

# CONNECT DATABASE
conn = sqlite3.connect("database/attendance.db")
cursor = conn.cursor()

# CHECK IF EMPLOYEE ALREADY EXISTS
cursor.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,))
check = cursor.fetchone()

if check:
    print("Employee already exists")
    conn.close()
    exit()

# INSERT EMPLOYEE
cursor.execute("""
INSERT INTO employees VALUES (?,?,?,?,?)
""",(emp_id,name,shift_start,shift_end,working_hours))

conn.commit()
conn.close()

print("Employee saved in database")

# START CAMERA AFTER DATABASE CLOSE
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    cv2.imshow("Register Employee - Press S to Capture", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):
        cv2.imwrite(f"dataset/{emp_id}.jpg", frame)
        print(f"Image saved: dataset/{emp_id}.jpg")
        break

cap.release()
cv2.destroyAllWindows()