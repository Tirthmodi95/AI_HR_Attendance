import sqlite3
from datetime import datetime

def add_notification(msg):

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO notifications(message,date)
    VALUES(?,?)
    """, (msg, datetime.now()))

    conn.commit()
    conn.close()