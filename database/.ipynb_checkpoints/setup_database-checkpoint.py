import sqlite3

conn = sqlite3.connect("database/attendance.db")
cursor = conn.cursor()

# Create employees table
cursor.execute("""
CREATE TABLE IF NOT EXISTS employees(
    emp_id TEXT PRIMARY KEY,
    name TEXT
)
""")

# Create attendance table
cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance(
    emp_id TEXT,
    date TEXT,
    in_time TEXT,
    out_time TEXT,
    status TEXT
)
""")

conn.commit()
conn.close()

print("Database and tables created successfully")