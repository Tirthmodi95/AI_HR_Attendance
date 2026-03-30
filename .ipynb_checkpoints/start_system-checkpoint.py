import os

print("AI HR Attendance System")

print("1. Register Employee")
print("2. Start Attendance Camera")
print("3. Start Dashboard")

choice = input("Select Option: ")

if choice == "1":
    os.system("py -3.10 register_employee.py")

elif choice == "2":
    os.system("py -3.10 attendance_system.py")

elif choice == "3":
    os.system("py -3.10 app.py")