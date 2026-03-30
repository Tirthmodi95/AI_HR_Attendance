import smtplib
from email.mime.text import MIMEText
import sqlite3
import yagmail

yag = yagmail.SMTP("bitsjin41@bitbaroda.com","bunny@1212")

yag.send(
to="bitsjin41@bitbaroda.com",
subject="Monthly Attendance",
contents="Attendance Report Attached",
attachments="monthly_report.xlsx"
)

conn = sqlite3.connect("database/attendance.db")

cursor = conn.cursor()

cursor.execute("SELECT * FROM attendance")

data = cursor.fetchall()

message = "\n".join(str(row) for row in data)

msg = MIMEText(message)

msg["Subject"] = "Daily Attendance Report"

msg["From"] = "your_email@gmail.com"
msg["To"] = "hr@company.com"

server = smtplib.SMTP("smtp.gmail.com",587)

server.starttls()

server.login("your_email@gmail.com","app_password")

server.send_message(msg)

server.quit()

print("Email Sent")