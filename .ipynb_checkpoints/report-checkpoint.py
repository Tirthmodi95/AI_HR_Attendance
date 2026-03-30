import sqlite3
import pandas as pd

conn = sqlite3.connect("database/attendance.db")

df = pd.read_sql_query("SELECT * FROM attendance", conn)

df.to_excel("monthly_report.xlsx", index=False)

print("Report Generated: monthly_report.xlsx")