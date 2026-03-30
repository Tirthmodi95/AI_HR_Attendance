from flask import Flask, render_template, Response, request, redirect
import sqlite3
import matplotlib.pyplot as plt
import cv2

app = Flask(__name__)

@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "admin123":
            return redirect("/")

    return render_template("login.html")

@app.route("/register", methods=["GET","POST"])
def register():

    if request.method == "POST":

        emp_id = request.form["emp_id"]
        name = request.form["name"]
        shift_start = request.form["shift_start"]
        shift_end = request.form["shift_end"]
        work_hours = request.form["work_hours"]

        conn = sqlite3.connect("database/attendance.db")
        cursor = conn.cursor()

        cursor.execute(
        "INSERT INTO employees VALUES (?,?,?,?,?)",
        (emp_id,name,shift_start,shift_end,work_hours)
        )

        conn.commit()
        conn.close()

    return render_template("register.html")

def get_attendance():

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT emp_id,date,in_time,out_time,total_hours,status
    FROM attendance
    """)

    data = cursor.fetchall()

    conn.close()

    return data

    cursor.execute("SELECT * FROM attendance")

    data = cursor.fetchall()

    conn.close()

    return data


@app.route("/")
def dashboard():

    data = get_attendance()

    return render_template(
        "dashboard.html",
        attendance=data
    )

def gen_frames():

    cap = cv2.VideoCapture(0)

    while True:

        success, frame = cap.read()

        if not success:
            break

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_chart():

    conn = sqlite3.connect("database/attendance.db")

    df = pd.read_sql_query("SELECT status FROM attendance", conn)

    chart = df['status'].value_counts()

    chart.plot(kind='bar')

    plt.savefig("static/chart.png")

if __name__ == "__main__":
    app.run(debug=True)