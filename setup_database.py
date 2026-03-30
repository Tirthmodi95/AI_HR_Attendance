import sqlite3
import os

# create database folder if not exists
if not os.path.exists("database"):
    os.makedirs("database")

conn = sqlite3.connect("database/attendance.db")
cursor = conn.cursor()

# Employee table
cursor.execute("""
CREATE TABLE IF NOT EXISTS employees(
emp_id TEXT PRIMARY KEY,
name TEXT,
shift_start TEXT,
shift_end TEXT,
work_hours INTEGER
)
""")

# Attendance table
cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance(
emp_id TEXT,
date TEXT,
in_time TEXT,
out_time TEXT,
total_hours REAL,
status TEXT
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS admin(
username TEXT,
password TEXT
)
""")

cursor.execute(
"INSERT OR IGNORE INTO admin VALUES (?,?)",
("admin","admin123")
)

conn.commit()
conn.close()

print("Database and tables created successfully")