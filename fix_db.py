import sqlite3

conn = sqlite3.connect("database/attendance.db")
cursor = conn.cursor()

cursor.execute("""
ALTER TABLE notifications
ADD COLUMN status TEXT DEFAULT 'Pending'
""")

conn.commit()
conn.close()

print("status column added successfully")