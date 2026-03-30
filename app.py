from flask import Flask, render_template, Response, request, redirect, send_file, send_from_directory,session,flash, jsonify, url_for
import sqlite3
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from attendance_system import markAttendance
import face_recognition
import numpy as np
import os
import time
from datetime import datetime, timedelta

from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

from reportlab.lib.pagesizes import A4

import base64
import qrcode
from reportlab.platypus import Image
from num2words import num2words
import random
import hmac

from scipy.spatial import distance as dist
from deepface import DeepFace
from werkzeug.security import check_password_hash

app = Flask(__name__)
app.secret_key = os.getenv("APP_SECRET_KEY", "AI_HR_SECRET_2026")
app.config["SESSION_PERMANENT"] = True
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.getenv("FLASK_ENV", "").lower() == "production"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB request limit
known_face_cache = {}

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
ADMIN_PASSWORD_HASH = os.getenv("ADMIN_PASSWORD_HASH", "").strip()

# Basic in-memory brute-force protection for login endpoints.
LOGIN_RATE_LIMIT_WINDOW_SEC = 300
LOGIN_MAX_ATTEMPTS = 8
login_attempts = {}

# Performance tuning for larger employee datasets.
RECOGNITION_EVERY_N_FRAMES = 3
MAX_FACES_PER_FRAME = 3
FACE_MATCH_TOLERANCE = 0.48
STREAM_JPEG_QUALITY = 75
STREAM_FRAME_WIDTH = 960
STREAM_FRAME_HEIGHT = 540

def is_admin_logged_in():
    # Keep compatibility with existing flow where some routes check
    # "admin" and others check "admin_access".
    return bool(session.get("admin") or session.get("admin_access"))


def verify_admin_credentials(username, password):
    if username != ADMIN_USERNAME:
        return False
    if ADMIN_PASSWORD_HASH:
        return check_password_hash(ADMIN_PASSWORD_HASH, password or "")
    return hmac.compare_digest(str(ADMIN_PASSWORD), str(password or ""))


def get_client_ip():
    x_forwarded_for = request.headers.get("X-Forwarded-For", "").strip()
    if x_forwarded_for:
        return x_forwarded_for.split(",")[0].strip()
    return (request.remote_addr or "unknown").strip()


def is_login_rate_limited(client_ip):
    now = time.time()
    data = login_attempts.get(client_ip)
    if not data:
        return False

    if now >= data["until"]:
        login_attempts.pop(client_ip, None)
        return False

    return data["count"] >= LOGIN_MAX_ATTEMPTS


def record_login_failure(client_ip):
    now = time.time()
    data = login_attempts.get(client_ip)
    if not data or now >= data["until"]:
        login_attempts[client_ip] = {
            "count": 1,
            "until": now + LOGIN_RATE_LIMIT_WINDOW_SEC
        }
        return

    data["count"] += 1


def clear_login_failures(client_ip):
    login_attempts.pop(client_ip, None)


def allowed_image_file(filename):
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in {"jpg", "jpeg", "png"}

def get_db():
    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn

def parse_time(t):
    if not t:
        return None

    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(t, fmt)
        except:
            continue
    return None

# LOAD IMAGES
images = []
ids = []

path = "dataset"

for file in os.listdir(path):
    img = cv2.imread(f"{path}/{file}")
    if img is not None:
        images.append(img)
        ids.append(os.path.splitext(file)[0])

def findEncodings(images, ids):
    encodes = []
    valid_ids = []
    for img, emp_id in zip(images, ids):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        enc = face_recognition.face_encodings(img)
        if len(enc) > 0:
            encodes.append(enc[0])
            valid_ids.append(emp_id)
    return encodes, valid_ids

encodeListKnown, ids = findEncodings(images, ids)
known_encodings_np = np.array(encodeListKnown) if encodeListKnown else np.empty((0, 128))

print("Encoding Ready (Flask)")

last_detected = {}

def ensure_performance_indexes():
    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()
    statements = [
        "CREATE INDEX IF NOT EXISTS idx_attendance_emp_date ON attendance(emp_id, date)",
        "CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date)",
        "CREATE INDEX IF NOT EXISTS idx_leaves_emp_status_dates ON leaves(emp_id, status, from_date, to_date)",
        "CREATE INDEX IF NOT EXISTS idx_notifications_emp_read ON notifications(emp_id, is_read)",
        "CREATE INDEX IF NOT EXISTS idx_requests_status ON requests(status)",
        "CREATE INDEX IF NOT EXISTS idx_profile_req_status ON profile_update_requests(status)",
    ]
    for stmt in statements:
        try:
            cursor.execute(stmt)
        except sqlite3.OperationalError:
            # Some optional tables may not exist yet on fresh DBs.
            pass
    conn.commit()
    conn.close()

ensure_performance_indexes()

def ensure_master_data():
    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS departments(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS access_roles(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS employment_types(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS countries(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cities(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        country_id INTEGER NOT NULL,
        name TEXT NOT NULL,
        UNIQUE(country_id, name),
        FOREIGN KEY(country_id) REFERENCES countries(id) ON DELETE CASCADE
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS states(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        country_id INTEGER NOT NULL,
        name TEXT NOT NULL,
        UNIQUE(country_id, name),
        FOREIGN KEY(country_id) REFERENCES countries(id) ON DELETE CASCADE
    )
    """)

    cursor.execute("PRAGMA table_info(employees)")
    cols = [r[1] for r in cursor.fetchall()]
    if "access_role" not in cols:
        cursor.execute(
            "ALTER TABLE employees ADD COLUMN access_role TEXT DEFAULT 'Employee'"
        )
    if "title" not in cols:
        cursor.execute(
            "ALTER TABLE employees ADD COLUMN title TEXT DEFAULT 'Mr.'"
        )
    if "country" not in cols:
        cursor.execute(
            "ALTER TABLE employees ADD COLUMN country TEXT"
        )
    if "city" not in cols:
        cursor.execute(
            "ALTER TABLE employees ADD COLUMN city TEXT"
        )
    if "state" not in cols:
        cursor.execute(
            "ALTER TABLE employees ADD COLUMN state TEXT"
        )

    for name in ["HR", "IT", "Sales", "Accounts", "Admin"]:
        cursor.execute(
            "INSERT OR IGNORE INTO departments(name) VALUES(?)",
            (name,)
        )

    for name in ["Admin", "Employee"]:
        cursor.execute(
            "INSERT OR IGNORE INTO access_roles(name) VALUES(?)",
            (name,)
        )

    for name in ["Full Time", "Part Time", "Contract", "Permanent"]:
        cursor.execute(
            "INSERT OR IGNORE INTO employment_types(name) VALUES(?)",
            (name,)
        )

    for c in ["India", "United States", "United Kingdom", "Canada", "UAE"]:
        cursor.execute("INSERT OR IGNORE INTO countries(name) VALUES(?)", (c,))

    cursor.execute("SELECT id, name FROM countries")
    country_map = {name: cid for cid, name in cursor.fetchall()}

    seed_cities = {
        "India": ["Vadodara", "Ahmedabad", "Surat", "Mumbai", "Delhi", "Bengaluru", "Pune", "Hyderabad"],
        "United States": ["New York", "San Francisco", "Chicago", "Austin", "Seattle"],
        "United Kingdom": ["London", "Manchester", "Birmingham"],
        "Canada": ["Toronto", "Vancouver", "Montreal"],
        "UAE": ["Dubai", "Abu Dhabi", "Sharjah"]
    }
    seed_states = {
        "India": ["Gujarat", "Maharashtra", "Karnataka", "Delhi", "Tamil Nadu"],
        "United States": ["California", "Texas", "New York", "Washington"],
        "United Kingdom": ["England", "Scotland", "Wales"],
        "Canada": ["Ontario", "British Columbia", "Quebec"],
        "UAE": ["Dubai", "Abu Dhabi", "Sharjah"]
    }
    for country_name, states in seed_states.items():
        cid = country_map.get(country_name)
        if not cid:
            continue
        for state in states:
            cursor.execute(
                "INSERT OR IGNORE INTO states(country_id, name) VALUES(?, ?)",
                (cid, state)
            )

    for country_name, cities in seed_cities.items():
        cid = country_map.get(country_name)
        if not cid:
            continue
        for city in cities:
            cursor.execute(
                "INSERT OR IGNORE INTO cities(country_id, name) VALUES(?, ?)",
                (cid, city)
            )

    conn.commit()
    conn.close()

def get_departments():
    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM departments ORDER BY name")
    rows = cursor.fetchall()
    conn.close()
    return [r["name"] for r in rows]

def get_master_list(table_name):
    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(f"SELECT name FROM {table_name} ORDER BY name")
    rows = cursor.fetchall()
    conn.close()
    return [r["name"] for r in rows]

def get_countries():
    return get_master_list("countries")

def get_states(country_name=None):
    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    if country_name:
        cursor.execute("""
            SELECT s.name
            FROM states s
            JOIN countries k ON k.id = s.country_id
            WHERE k.name=?
            ORDER BY s.name
        """, (country_name,))
    else:
        cursor.execute("SELECT name FROM states ORDER BY name")
    rows = cursor.fetchall()
    conn.close()
    return [r["name"] for r in rows]

def get_cities(country_name=None):
    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    if country_name:
        cursor.execute("""
            SELECT c.name
            FROM cities c
            JOIN countries k ON k.id = c.country_id
            WHERE k.name=?
            ORDER BY c.name
        """, (country_name,))
    else:
        cursor.execute("SELECT name FROM cities ORDER BY name")
    rows = cursor.fetchall()
    conn.close()
    return [r["name"] for r in rows]

ensure_master_data()


@app.after_request
def add_security_headers(response):
    # Security headers for browser-side hardening.
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "font-src 'self' data: https://cdnjs.cloudflare.com https://fonts.gstatic.com; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )
    if response.mimetype == "text/html":
        response.headers.setdefault("Cache-Control", "no-store")
    return response

def add_notification(msg, emp_id=None):
    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO notifications (emp_id, message, created_on)
    VALUES (?, ?, datetime('now'))
    """, (emp_id, msg))

    conn.commit()
    conn.close()


@app.route('/dataset/<filename>')
def dataset(filename):
    return send_from_directory('dataset', filename)

@app.route("/login", methods=["GET","POST"])
def login():
    login_error = ""
    username = ""

    if request.method == "POST":
        client_ip = get_client_ip()
        if is_login_rate_limited(client_ip):
            login_error = "Too many failed attempts. Please try again in 5 minutes."
            return render_template("login.html", login_error=login_error, username=username)

        username = request.form.get("username")
        password = request.form.get("password")


        # ---------------- ADMIN LOGIN ----------------
        if verify_admin_credentials(username, password):

            session.clear()
            session["admin"] = "admin"
            session["admin_access"] = True
            session.permanent = True
            clear_login_failures(client_ip)

            return redirect("/dashboard")


        # ---------------- EMPLOYEE LOGIN ----------------
        conn = sqlite3.connect("database/attendance.db")
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT *
            FROM employees
            WHERE emp_id=?
        """,(username,))

        emp = cursor.fetchone()


        if emp and hmac.compare_digest(str(emp["password"]), str(password or "")):

                session.clear()

                session["emp"] = str(emp["emp_id"])
                session["emp_name"] = emp["name"]

                session.permanent = True


                # ---------------- NOTIFICATION CHECK ----------------

                cursor.execute("""

                SELECT message

                FROM notifications

                WHERE emp_id=? AND is_read=0

                """,(emp["emp_id"],))


                notes = cursor.fetchall()


                for n in notes:

                    flash(n["message"])


                cursor.execute("""

                UPDATE notifications

                SET is_read=1

                WHERE emp_id=?

                """,(emp["emp_id"],))


                conn.commit()
                conn.close()
                clear_login_failures(client_ip)

                return redirect("/emp_dashboard")


        conn.close()

        login_error = "Invalid ID or Password"
        record_login_failure(client_ip)
        return render_template("login.html", login_error=login_error, username=username)


    return render_template("login.html", login_error=login_error, username=username)

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

@app.route("/")
def home():

    if "admin" in session:
        return redirect("/dashboard")

    if "emp" in session:
        return redirect("/emp_dashboard")

    return redirect("/login")

@app.route("/clear_images/<emp_id>")
def clear_images(emp_id):

    folder = "dataset"

    if os.path.exists(folder):

        for file in os.listdir(folder):

            if file.startswith(emp_id + "_"):

                os.remove(os.path.join(folder, file))

    return "old images cleared"

@app.route("/register", methods=["GET","POST"])
def register():

    if not session.get("admin_access"):
        return redirect("/login")

    message = None
    departments = get_departments()
    access_roles = get_master_list("access_roles")
    employment_types = get_master_list("employment_types")
    countries = get_countries()
    default_country = countries[0] if countries else None
    states = get_states(default_country) if default_country else []
    cities = get_cities(default_country) if default_country else []

    if request.method == "POST":

        emp_id = request.form["emp_id"]
        name = request.form["name"]
        shift_start = request.form["shift_start"]
        shift_end = request.form["shift_end"]
        working_hours = float(request.form.get("working_hours", 8))
        monthly_salary = float(request.form.get("monthly_salary", 0))

        # Employment type role
        role = request.form.get("role", "Full Time")
        access_role = request.form.get("access_role", "Employee")
        title = request.form.get("title", "Mr.")
        country = request.form.get("country", "")
        state = request.form.get("state", "")
        city = request.form.get("city", "")
        address_line = request.form.get("address_line", "").strip()
        full_address = ", ".join([x for x in [address_line, city, state, country] if x])

        clear_images(emp_id)

        # Salary Structure
        basic = monthly_salary * 0.5
        hra = basic * 0.4
        conveyance = 1600
        medical = 1250
        special = monthly_salary - (basic + hra + conveyance + medical)

        pf_percent = 12
        esic_percent = 0.75
        professional_tax = 200
        bonus_percent = 8.33

        # Leave by Role
        def get_leave_by_role(role):
            if role == "Full Time":
                return {"CL": 12, "SL": 12, "PL": 18}
            elif role == "Part Time":
                return {"CL": 6, "SL": 6, "PL": 10}
            elif role == "Contract":
                return {"CL": 4, "SL": 4, "PL": 8}
            elif role == "Permanent":
                return {"CL": 15, "SL": 12, "PL": 20}
            else:
                return {"CL": 10, "SL": 10, "PL": 12}

        leave_data = get_leave_by_role(role)

        conn = sqlite3.connect("database/attendance.db")
        conn.execute("PRAGMA foreign_keys = ON")
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,))
        check = cursor.fetchone()

        if check:
            message = "Employee already exists"
        else:
            default_password = request.form.get("default_password", "").strip()
            if not default_password:
                name_part = request.form["name"].replace(" ", "")[:4].upper()
                default_password = f"{name_part}{emp_id}"

            cursor.execute("""
            INSERT INTO employees(
            emp_id,name,email,phone,department,join_date,address,
            shift_start,shift_end,working_hours,
            basic_salary,hra,conveyance,medical,special_allowance,
            pf_percent,esic_percent,professional_tax,bonus_percent,role,
            password,access_role,title,country,state,city
            )
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (

            emp_id,
            request.form["name"],
            request.form["email"],
            request.form["phone"],
            request.form["department"],
            request.form["join_date"],
            full_address,
            request.form["shift_start"],
            request.form["shift_end"],
            request.form["working_hours"],
            basic,                # ✅ FIX: use calculated values
            hra,
            conveyance,
            medical,
            special,
            pf_percent,
            esic_percent,
            professional_tax,
            bonus_percent,
            role,
            default_password,
            access_role,
            title,
            country,
            state,
            city

            ))

            for lt in ["CL", "SL", "PL"]:
                cursor.execute("""
                INSERT INTO leave_balance (emp_id, leave_type, total, used)
                VALUES (?, ?, ?, 0)
                """, (emp_id, lt, leave_data[lt]))

            conn.commit()

            add_notification(f"Employee {emp_id} Registered ({access_role}) with role {role}")

            message = "Employee created successfully. Now capture face."

        conn.close()
        departments = get_departments()
        access_roles = get_master_list("access_roles")
        employment_types = get_master_list("employment_types")
        countries = get_countries()
        selected_country = request.form.get("country", default_country)
        states = get_states(selected_country) if selected_country else []
        cities = get_cities(selected_country) if selected_country else []

    return render_template(
        "register.html",
        message=message,
        departments=departments,
        access_roles=access_roles,
        employment_types=employment_types,
        countries=countries,
        states=states,
        cities=cities
    )

def get_attendance():

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    cursor = conn.cursor()

    cursor.execute(
    "SELECT emp_id,date,in_time,out_time,total_hours,status FROM attendance"
    )

    data = cursor.fetchall()

    conn.close()

    return data


@app.route("/dashboard")
def dashboard():

    # 🔒 Admin Session Check
    if not session.get("admin_access"):
        return redirect("/login")

    # ✅ Your Existing Logic
    auto_credit_leave()
    carry_forward_leave()

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT a.emp_id,
           e.name,
           a.date,
           a.in_time,
           a.out_time,
           IFNULL(a.total_hours, 0),
           a.status
    FROM attendance a
    INNER JOIN employees e ON a.emp_id = e.emp_id
    ORDER BY a.date DESC
    """)

    attendance = cursor.fetchall()

    conn.close()

    return render_template("dashboard.html", attendance=attendance)

def _status_jpeg(message):
    canvas = np.zeros((540, 960, 3), dtype=np.uint8)
    canvas[:] = (20, 29, 54)
    cv2.putText(canvas, "Live Stream Status", (40, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(canvas, message, (40, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (98, 186, 255), 2)
    cv2.putText(canvas, "Check camera connection/source and retry.", (40, 235),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 227, 242), 1)
    ret, buffer = cv2.imencode(".jpg", canvas)
    return buffer.tobytes() if ret else b""


def gen_frames(camera_source=0):

    cap = cv2.VideoCapture(camera_source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, STREAM_FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, STREAM_FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

    if not cap.isOpened():
        frame = _status_jpeg(f"Source unavailable: {camera_source}")
        for _ in range(30):
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.2)
        return

    fail_count = 0
    frame_count = 0

    while True:

        success, img = cap.read()
        if not success:
            fail_count += 1
            frame = _status_jpeg(f"No frame from source: {camera_source}")
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            if fail_count > 15:
                break
            time.sleep(0.1)
            continue

        fail_count = 0
        frame_count += 1

        should_recognize = (
            known_encodings_np.size > 0 and
            frame_count % RECOGNITION_EVERY_N_FRAMES == 0
        )

        if should_recognize:
            small = cv2.resize(img, (0, 0), None, 0.25, 0.25)
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            faces = face_recognition.face_locations(small)
            encodes = face_recognition.face_encodings(small, faces)

            for encodeFace, faceLoc in zip(encodes[:MAX_FACES_PER_FRAME], faces[:MAX_FACES_PER_FRAME]):

                faceDis = face_recognition.face_distance(known_encodings_np, encodeFace)
                if faceDis.size == 0:
                    continue

                matchIndex = int(np.argmin(faceDis))
                best_distance = float(faceDis[matchIndex])

                if best_distance <= FACE_MATCH_TOLERANCE:

                    emp_id = ids[matchIndex]

                    y1, x2, y2, x1 = faceLoc
                    y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

                    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                    cv2.putText(img, emp_id, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

                    now_time = datetime.now().timestamp()

                    if emp_id not in last_detected or now_time - last_detected[emp_id] > 5:

                        markAttendance(emp_id)
                        last_detected[emp_id] = now_time

        ret, buffer = cv2.imencode(
            '.jpg',
            img,
            [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_JPEG_QUALITY]
        )
        if not ret:
            continue

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()

@app.route('/video_feed')
def video_feed():
    if not is_admin_logged_in():
        return redirect("/login")
    return Response(gen_frames(0),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed/<int:camera_id>')
def video_feed_camera(camera_id):
    if not is_admin_logged_in():
        return redirect("/login")
    return Response(gen_frames(camera_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed_source')
def video_feed_source():
    if not is_admin_logged_in():
        return redirect("/login")

    source = request.args.get("source", "").strip()
    if not source:
        return "Missing source", 400

    source_lower = source.lower()
    if source.isdigit():
        parsed_source = int(source)
    elif source_lower.startswith(("rtsp://", "http://", "https://")):
        parsed_source = source
    else:
        return "Invalid source format", 400

    return Response(gen_frames(parsed_source),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_chart():

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    df = pd.read_sql_query("SELECT status FROM attendance", conn)

    if not df.empty:

        chart = df["status"].value_counts()

        plt.figure()

        chart.plot(kind="bar")

        plt.title("Attendance Summary")

        plt.savefig("static/chart.png")

        plt.close()

    conn.close()


@app.route("/report")
def report():
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    df = pd.read_sql_query("SELECT * FROM attendance", conn)

    file="monthly_report.xlsx"

    df.to_excel(file,index=False)

    conn.close()

    return send_file(file, as_attachment=True)

@app.route("/employees")
def employee():

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # employee list
    cursor.execute("""
    SELECT
        emp_id,
        name,
        shift_start,
        shift_end,
        working_hours,
        department,
        COALESCE(access_role, 'Employee') AS access_role
    FROM employees
    ORDER BY emp_id
    """)
    employees = cursor.fetchall()

    # count pending profile requests
    cursor.execute("""
    SELECT COUNT(*)
    FROM profile_update_requests
    WHERE status='Pending'
    """)

    pending_count = cursor.fetchone()[0]

    conn.close()

    return render_template(
        "employees.html",
        employees=employees,
        pending_count=pending_count
    )

@app.route("/master")
def master():
    if not is_admin_logged_in():
        return redirect("/login")

    return render_template(
        "master.html",
        departments=get_master_list("departments"),
        access_roles=get_master_list("access_roles"),
        employment_types=get_master_list("employment_types"),
        countries=get_master_list("countries"),
        states=get_states(),
        cities=get_cities()
    )

@app.route("/master/add", methods=["POST"])
def master_add():
    if not is_admin_logged_in():
        return redirect("/login")

    master_type = request.form.get("master_type", "").strip()
    name = request.form.get("name", "").strip()
    country_name = request.form.get("country_name", "").strip()

    if not name:
        flash("Name is required")
        return redirect("/master")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    allowed = {
        "department": "departments",
        "access_role": "access_roles",
        "employment_type": "employment_types",
        "country": "countries",
        "state": "states",
        "city": "cities"
    }
    table = allowed.get(master_type)
    if not table:
        conn.close()
        flash("Invalid master type")
        return redirect("/master")

    try:
        if table in ("cities", "states"):
            cursor.execute("SELECT id FROM countries WHERE name=?", (country_name,))
            row = cursor.fetchone()
            if not row:
                flash("Select a valid country")
                conn.close()
                return redirect("/master")
            cursor.execute(
                f"INSERT INTO {table}(country_id, name) VALUES(?, ?)",
                (row[0], name)
            )
        else:
            cursor.execute(f"INSERT INTO {table}(name) VALUES(?)", (name,))
        conn.commit()
        flash(f"{master_type.replace('_', ' ').title()} '{name}' added")
    except sqlite3.IntegrityError:
        flash(f"{master_type.replace('_', ' ').title()} '{name}' already exists")
    finally:
        conn.close()

    return redirect("/master")

@app.route("/master/remove", methods=["POST"])
def master_remove():
    if not is_admin_logged_in():
        return redirect("/login")

    master_type = request.form.get("master_type", "").strip()
    name = request.form.get("name", "").strip()
    country_name = request.form.get("country_name", "").strip()

    if not name:
        flash("Select a value to remove")
        return redirect("/master")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    if master_type == "department":
        cursor.execute(
            "SELECT COUNT(*) FROM employees WHERE COALESCE(department, '') = ?",
            (name,)
        )
        used = cursor.fetchone()[0]
        if used > 0:
            conn.close()
            flash(f"Cannot remove '{name}'. It is assigned to employees.")
            return redirect("/master")
        cursor.execute("DELETE FROM departments WHERE name = ?", (name,))

    elif master_type == "access_role":
        cursor.execute(
            "SELECT COUNT(*) FROM employees WHERE COALESCE(access_role, 'Employee') = ?",
            (name,)
        )
        used = cursor.fetchone()[0]
        if used > 0:
            conn.close()
            flash(f"Cannot remove '{name}'. It is assigned to employees.")
            return redirect("/master")
        cursor.execute("DELETE FROM access_roles WHERE name = ?", (name,))

    elif master_type == "employment_type":
        cursor.execute(
            "SELECT COUNT(*) FROM employees WHERE COALESCE(role, 'Full Time') = ?",
            (name,)
        )
        used = cursor.fetchone()[0]
        if used > 0:
            conn.close()
            flash(f"Cannot remove '{name}'. It is assigned to employees.")
            return redirect("/master")
        cursor.execute("DELETE FROM employment_types WHERE name = ?", (name,))

    elif master_type == "country":
        cursor.execute("SELECT id FROM countries WHERE name=?", (name,))
        row = cursor.fetchone()
        if not row:
            conn.close()
            flash("Country not found")
            return redirect("/master")
        cid = row[0]
        cursor.execute("SELECT COUNT(*) FROM employees WHERE COALESCE(country, '')=?", (name,))
        used = cursor.fetchone()[0]
        if used > 0:
            conn.close()
            flash(f"Cannot remove '{name}'. It is assigned to employees.")
            return redirect("/master")
        cursor.execute("DELETE FROM cities WHERE country_id=?", (cid,))
        cursor.execute("DELETE FROM states WHERE country_id=?", (cid,))
        cursor.execute("DELETE FROM countries WHERE id=?", (cid,))

    elif master_type == "state":
        if country_name:
            cursor.execute("SELECT id FROM countries WHERE name=?", (country_name,))
            crow = cursor.fetchone()
            if not crow:
                conn.close()
                flash("Invalid country selected")
                return redirect("/master")
            cid = crow[0]
            cursor.execute("SELECT COUNT(*) FROM employees WHERE COALESCE(state, '')=?", (name,))
            used = cursor.fetchone()[0]
            if used > 0:
                conn.close()
                flash(f"Cannot remove '{name}'. It is assigned to employees.")
                return redirect("/master")
            cursor.execute("DELETE FROM states WHERE country_id=? AND name=?", (cid, name))
        else:
            cursor.execute("SELECT COUNT(*) FROM employees WHERE COALESCE(state, '')=?", (name,))
            used = cursor.fetchone()[0]
            if used > 0:
                conn.close()
                flash(f"Cannot remove '{name}'. It is assigned to employees.")
                return redirect("/master")
            cursor.execute("DELETE FROM states WHERE name=?", (name,))

    elif master_type == "city":
        if country_name:
            cursor.execute("SELECT id FROM countries WHERE name=?", (country_name,))
            crow = cursor.fetchone()
            if not crow:
                conn.close()
                flash("Invalid country selected")
                return redirect("/master")
            cid = crow[0]
            cursor.execute("SELECT COUNT(*) FROM employees WHERE COALESCE(city, '')=?", (name,))
            used = cursor.fetchone()[0]
            if used > 0:
                conn.close()
                flash(f"Cannot remove '{name}'. It is assigned to employees.")
                return redirect("/master")
            cursor.execute("DELETE FROM cities WHERE country_id=? AND name=?", (cid, name))
        else:
            cursor.execute("SELECT COUNT(*) FROM employees WHERE COALESCE(city, '')=?", (name,))
            used = cursor.fetchone()[0]
            if used > 0:
                conn.close()
                flash(f"Cannot remove '{name}'. It is assigned to employees.")
                return redirect("/master")
            cursor.execute("DELETE FROM cities WHERE name=?", (name,))

    else:
        conn.close()
        flash("Invalid master type")
        return redirect("/master")

    conn.commit()
    conn.close()
    flash(f"{master_type.replace('_', ' ').title()} '{name}' removed")
    return redirect("/master")

@app.route("/department/add", methods=["GET", "POST"])
def add_department():
    if request.method == "GET":
        return redirect("/master")
    if not is_admin_logged_in():
        return redirect("/login")
    name = request.form.get("department_name", "").strip()
    if not name:
        flash("Department name is required")
        return redirect("/register")
    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO departments(name) VALUES(?)", (name,))
        conn.commit()
        flash(f"Department '{name}' added")
    except sqlite3.IntegrityError:
        flash(f"Department '{name}' already exists")
    finally:
        conn.close()
    return redirect("/register")

@app.route("/department/remove", methods=["GET", "POST"])
def remove_department():
    if request.method == "GET":
        return redirect("/master")
    if not is_admin_logged_in():
        return redirect("/login")
    name = request.form.get("department_name", "").strip()
    if not name:
        flash("Select a department to remove")
        return redirect("/register")
    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT COUNT(*) FROM employees WHERE COALESCE(department, '') = ?",
        (name,)
    )
    used = cursor.fetchone()[0]
    if used > 0:
        conn.close()
        flash(f"Cannot remove '{name}'. It is assigned to employees.")
        return redirect("/register")
    cursor.execute("DELETE FROM departments WHERE name = ?", (name,))
    conn.commit()
    conn.close()
    flash(f"Department '{name}' removed")
    return redirect("/register")

@app.route("/api/countries")
def api_countries():
    if not is_admin_logged_in():
        return jsonify([])
    return jsonify(get_countries())

@app.route("/api/cities")
def api_cities():
    if not is_admin_logged_in():
        return jsonify([])
    country_name = request.args.get("country", "").strip()
    return jsonify(get_cities(country_name if country_name else None))

@app.route("/api/states")
def api_states():
    if not is_admin_logged_in():
        return jsonify([])
    country_name = request.args.get("country", "").strip()
    return jsonify(get_states(country_name if country_name else None))

@app.context_processor
def inject_notifications():

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM requests WHERE status='Pending'")
    req1 = cursor.fetchone()[0]

    cursor.execute("""
    SELECT COUNT(*)
    FROM profile_update_requests
    WHERE status='Pending'
    """)
    req2 = cursor.fetchone()[0]

    conn.close()

    return dict(pending_count=req1 + req2)

@app.route("/delete/<emp_id>")
def delete_employee(emp_id):
    if not is_admin_logged_in():
        return redirect("/login")

    conn = get_db()
    cursor = conn.cursor()

    # delete attendance first (safe fallback)
    cursor.execute("DELETE FROM attendance WHERE emp_id=?", (emp_id,))
    cursor.execute("DELETE FROM employees WHERE emp_id=?", (emp_id,))

    conn.commit()
    conn.close()

    add_notification(f"Employee {emp_id} Deleted")

    return redirect("/employees")

@app.route("/edit/<emp_id>", methods=["GET","POST"])
def edit(emp_id):

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    cursor = conn.cursor()

    if request.method == "POST":

        name = request.form["name"]
        shift_start = request.form["shift_start"]
        shift_end = request.form["shift_end"]
        working_hours = request.form["working_hours"]

        cursor.execute("""
        UPDATE employees
        SET name=?, shift_start=?, shift_end=?, working_hours=?
        WHERE emp_id=?
        """, (name, shift_start, shift_end, working_hours, emp_id))

        conn.commit()
        conn.close()

        add_notification(f"Employee {emp_id} Updated")

        return redirect("/employees")

    cursor.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,))
    emp = cursor.fetchone()

    conn.close()

    return render_template("edit_employee.html", emp=emp)

@app.route("/performance")
def performance():

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    df = pd.read_sql_query("SELECT * FROM attendance", conn)

    df["total_hours"] = pd.to_numeric(df["total_hours"], errors="coerce").fillna(0)
    df["date"] = pd.to_datetime(df["date"])

    # ---------------- KPI ----------------
    total_hours = round(df["total_hours"].sum(), 2)
    late_count = df[df["status"]=="Late"].shape[0]
    present_days = df[df["status"].isin(["Full Day","Present"])].shape[0]

    # ---------------- EMPLOYEE SCORE ----------------
    # SCORE SYSTEM
    score_df = df.groupby("emp_id").agg({
        "total_hours": "sum",
        "status": lambda x: (x == "Late").sum()
    }).reset_index()

    score_df.columns = ["emp_id", "total_hours", "late_count"]

    # formula (customizable)
    score_df["score"] = score_df["total_hours"] - (score_df["late_count"] * 2)

    # BEST / WORST
    best_emp = score_df.sort_values("score", ascending=False).iloc[0]["emp_id"] if not score_df.empty else "N/A"
    worst_emp = score_df.sort_values("score").iloc[0]["emp_id"] if not score_df.empty else "N/A"

    # ---------------- HEATMAP ----------------
    heatmap = df.groupby("date").size().reset_index(name="count")

    heatmap_labels = heatmap["date"].astype(str).tolist()
    heatmap_values = heatmap["count"].tolist()

    # ---------------- CHART DATA ----------------
    emp_hours = df.groupby("emp_id")["total_hours"].sum().reset_index()

    conn.close()

    insight = f"Best Employee: {best_emp} | Needs Improvement: {worst_emp}"

    # ✅ ADD HERE
    add_notification(insight)

    return render_template(
    "performance.html",
    total_hours=total_hours,
    late_count=late_count,
    present_days=present_days,
    best_emp=best_emp,
    worst_emp=worst_emp,

    emp_labels=score_df["emp_id"].astype(str).tolist(),
    emp_hours=score_df["total_hours"].tolist(),

    scores=score_df.values.tolist(),

    heatmap_labels=heatmap_labels,
    heatmap_values=heatmap_values
)

def generate_monthly_chart():

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    df = pd.read_sql_query("SELECT date FROM attendance", conn)

    if not df.empty:

        df["date"] = pd.to_datetime(df["date"])

        monthly = df.groupby(df["date"].dt.month).size()

        plt.figure()

        monthly.plot(kind="bar")

        plt.title("Monthly Attendance")

        plt.xlabel("Month")

        plt.ylabel("Days Present")

        plt.savefig("static/monthly_chart.png")

        plt.close()

    conn.close()

def generate_hours_chart():

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    df = pd.read_sql_query(
        "SELECT emp_id,total_hours FROM attendance", conn
    )

    conn.close()

    if not df.empty:

        # convert to numeric
        df["total_hours"] = pd.to_numeric(df["total_hours"], errors="coerce")

        # remove null values
        df = df.dropna()

        if not df.empty:

            hours = df.groupby("emp_id")["total_hours"].sum()

            plt.figure()

            hours.plot(kind="bar")

            plt.title("Employee Working Hours")

            plt.xlabel("Employee ID")

            plt.ylabel("Hours")

            plt.savefig("static/hours_chart.png")

            plt.close()

def generate_late_chart():

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    df = pd.read_sql_query(
        "SELECT emp_id,status FROM attendance", conn
    )

    conn.close()

    if not df.empty:

        late = df[df["status"] == "Late"]

        if not late.empty:

            late = late.groupby("emp_id").size()

            plt.figure()

            late.plot(kind="bar")

            plt.title("Late Arrival Analysis")

            plt.xlabel("Employee ID")

            plt.ylabel("Late Count")

            plt.savefig("static/late_chart.png")

            plt.close()

@app.route("/edit_attendance/<emp_id>/<date>", methods=["GET", "POST"])
def edit_attendance(emp_id, date):

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    cursor = conn.cursor()

    if request.method == "POST":

        in_time = request.form.get("in_time")
        out_time = request.form.get("out_time")
        status = request.form.get("status")   # can be empty (Auto)
        approval = request.form.get("approval", "Pending")

        from datetime import datetime

        # ------------------ FETCH EMP DATA ------------------
        cursor.execute("""
            SELECT working_hours, shift_start 
            FROM employees 
            WHERE emp_id=?
        """, (emp_id,))
        emp_data = cursor.fetchone()

        working_hours = emp_data[0] if emp_data else 8
        shift_start = emp_data[1] if emp_data else None

        # ------------------ AUTO LEAVE ------------------
        if not in_time and not out_time:
            status = "Leave"
            total = 0

        else:
            try:
                # ------------------ HOURS CALCULATION FIX ------------------
                t1 = parse_time(in_time)
                t2 = parse_time(out_time)

                if t1 and t2:
                    total = round((t2 - t1).total_seconds() / 3600, 2)
                else:
                    total = 0

                # ------------------ ADMIN OVERRIDE ------------------
                if status == "Full Day":
                    total = working_hours

                elif status == "Half Day":
                    total = working_hours / 2

                elif status == "Absent":
                    total = 0

                elif status == "Leave":
                    total = 0

                else:
                    # ------------------ AUTO STATUS ------------------
                    if total >= working_hours:
                        status = "Full Day"
                    elif total >= working_hours / 2:
                        status = "Half Day"
                    else:
                        status = "Absent"

                    # ------------------ LATE CHECK ------------------
                    if shift_start and in_time:
                        try:
                            shift_dt = datetime.strptime(shift_start, "%H:%M")
                            in_dt = datetime.strptime(in_time, "%H:%M")

                            if in_dt > shift_dt:
                                status = "Late"
                        except:
                            pass

                    # ------------------ LATE PENALTY ------------------
                    cursor.execute("""
                        SELECT COUNT(*) FROM attendance
                        WHERE emp_id=? AND status='Late'
                    """, (emp_id,))
                    late_count = cursor.fetchone()[0]

                    if late_count >= 6:
                        status = "Leave"
                        total = 0
                    elif late_count >= 3:
                        status = "Half Day"
                        total = working_hours / 2

            except:
                total = 0

        # ------------------ UPDATE ------------------
        cursor.execute("""
            UPDATE attendance
            SET in_time=?, out_time=?, total_hours=?, status=?, approval=?
            WHERE emp_id=? AND date=?
        """, (in_time, out_time, total, status, approval, emp_id, date))

        conn.commit()
        conn.close()

        add_notification(f"Attendance updated for {emp_id}")

        return redirect("/dashboard")

    # ------------------ GET DATA ------------------
    cursor.execute("""
        SELECT * FROM attendance
        WHERE emp_id=? AND date=?
    """, (emp_id, date))

    record = cursor.fetchone()
    conn.close()

    return render_template("edit_attendance.html", record=record)


@app.route("/fix_hours")
def fix_hours():
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    from datetime import datetime

    # ✅ SMART TIME PARSER
    def parse_time(t):
        if not t:
            return None

        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                return datetime.strptime(t, fmt)
            except:
                continue
        return None

    cursor.execute("SELECT emp_id, date, in_time, out_time FROM attendance")
    rows = cursor.fetchall()

    for emp_id, date, in_time, out_time in rows:

        t1 = parse_time(in_time)
        t2 = parse_time(out_time)

        if t1 and t2:

            total = round((t2 - t1).total_seconds() / 3600, 2)

            # ❗ FIX NEGATIVE (midnight issue)
            if total < 0:
                total = 0

            cursor.execute("""
                UPDATE attendance
                SET total_hours=?
                WHERE emp_id=? AND date=?
            """, (total, emp_id, date))

    conn.commit()
    conn.close()

    return "✅ Hours recalculated correctly"

@app.route("/employee_detail/<emp_id>")
def employee_detail(emp_id):

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")
    cursor = conn.cursor()

    # employee info
    cursor.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,))
    emp = cursor.fetchone()

    # attendance
    cursor.execute("""
    SELECT date, in_time, out_time, total_hours, status
    FROM attendance
    WHERE emp_id=?
    ORDER BY date DESC
    """, (emp_id,))
    
    attendance = cursor.fetchall()

    conn.close()

    return render_template("employee_detail.html", emp=emp, attendance=attendance)

@app.route("/leave", methods=["GET","POST"])
def leave():

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()
    cursor.execute("SELECT emp_id, name FROM employees")
    employees = cursor.fetchall()
    # APPLY LEAVE
    if request.method == "POST":
        emp_id = request.form["emp_id"]
        from_date = request.form["from_date"]
        to_date = request.form["to_date"]
        reason = request.form["reason"]
        leave_type = request.form["leave_type"]

        cursor.execute("""
        INSERT INTO leaves(emp_id, from_date, to_date, reason, leave_type)
        VALUES (?,?,?,?,?)
        """, (emp_id, from_date, to_date, reason, leave_type))
        add_notification(f"Leave applied by {emp_id} from {from_date} to {to_date}")
        conn.commit()

    # ---------------- LEAVE TABLE ----------------
    cursor.execute("SELECT * FROM leaves ORDER BY id DESC")
    leaves = cursor.fetchall()

    # ---------------- DASHBOARD DATA ----------------
    import pandas as pd

    df = pd.read_sql_query("""
    SELECT 
        e.emp_id,
        e.name,
        e.role,
        SUM(CASE WHEN lb.leave_type='CL' THEN lb.total ELSE 0 END) as CL,
        SUM(CASE WHEN lb.leave_type='SL' THEN lb.total ELSE 0 END) as SL,
        SUM(CASE WHEN lb.leave_type='PL' THEN lb.total ELSE 0 END) as PL,
        SUM(CASE WHEN lb.leave_type='CL' THEN lb.used ELSE 0 END) as used_CL,
        SUM(CASE WHEN lb.leave_type='SL' THEN lb.used ELSE 0 END) as used_SL,
        SUM(CASE WHEN lb.leave_type='PL' THEN lb.used ELSE 0 END) as used_PL
    FROM employees e
    LEFT JOIN leave_balance lb ON e.emp_id = lb.emp_id
    GROUP BY e.emp_id
    """, conn)

    labels = df["name"].tolist()
    used = (df["used_CL"] + df["used_SL"] + df["used_PL"]).tolist()
    remaining = (df["CL"] + df["SL"] + df["PL"]).tolist()

    total_cl = int(df["CL"].sum())
    total_sl = int(df["SL"].sum())
    total_pl = int(df["PL"].sum())

    conn.close()

    return render_template(
        "leave.html",
        leaves=leaves,
        data=df.values.tolist(),
        labels=labels,
        used=used,
        remaining=remaining,
        total_cl=total_cl,
        total_sl=total_sl,
        total_pl=total_pl,
        employees=employees
    )

@app.route("/approve_leave/<int:leave_id>/<status>")
def approve_leave(leave_id, status):
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    # get leave details
    cursor.execute("""
    SELECT emp_id, leave_type, from_date, to_date
    FROM leaves
    WHERE id=?
    """,(leave_id,))

    leave = cursor.fetchone()

    emp_id = leave[0]
    leave_type = leave[1]
    from_date = leave[2]
    to_date = leave[3]

    from datetime import datetime

    # calculate days
    days = (
        datetime.strptime(to_date,"%Y-%m-%d")
        -
        datetime.strptime(from_date,"%Y-%m-%d")
    ).days + 1

    # update leave status
    cursor.execute("""
    UPDATE leaves
    SET status=?
    WHERE id=?
    """,(status,leave_id))

    # if approved → add used leave days
    if status == "Approved":

        cursor.execute("""
        UPDATE leave_balance
        SET used = used + ?
        WHERE emp_id=? AND leave_type=?
        """,(days,emp_id,leave_type))


        # notification
        cursor.execute("""
        INSERT INTO notifications(emp_id,message)
        VALUES(?,?)
        """,(emp_id,f"Leave Approved for {days} day(s)"))


    conn.commit()
    conn.close()

    return redirect("/leave")

@app.route("/admin_profile_requests")
def admin_profile_requests():
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
    SELECT *
    FROM profile_update_requests
    WHERE status='Pending'
    """)

    requests = cursor.fetchall()

    conn.close()

    return render_template(
    "admin_profile_requests.html",
    requests=requests
    )

@app.route("/approve_profile/<id>", methods=["POST"])
def approve_profile(id):
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    # get request
    cursor.execute("""
    SELECT emp_id,email,phone,address
    FROM profile_update_requests
    WHERE id=?
    """,(id,))

    req = cursor.fetchone()

    # get old values
    cursor.execute("""
    SELECT email,phone,address
    FROM employees
    WHERE emp_id=?
    """,(req[0],))

    old = cursor.fetchone()

    # update employee
    cursor.execute("""
    UPDATE employees
    SET email=?,phone=?,address=?
    WHERE emp_id=?
    """,(req[1],req[2],req[3],req[0]))

    # history
    cursor.execute("""
    INSERT INTO profile_change_history(
    emp_id,
    old_email,old_phone,old_address,
    new_email,new_phone,new_address,
    changed_on
    )
    VALUES(?,?,?,?,?,?,?,datetime('now'))
    """,(

    req[0],
    old[0],old[1],old[2],
    req[1],req[2],req[3]

    ))

    # mark approved
    cursor.execute("""
    UPDATE profile_update_requests
    SET status='Approved',
    approved_date=datetime('now')
    WHERE id=?
    """,(id,))

    # notification
    cursor.execute("""
    INSERT INTO notifications(emp_id,message)
    VALUES(?,?)
    """,(req[0],"Profile updated successfully"))

    conn.commit()
    conn.close()

    return redirect("/admin_profile_requests")

@app.route("/upload_profile_pic", methods=["POST"])
def upload_profile_pic():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    file = request.files.get("photo")
    if not file or not file.filename:
        flash("Invalid image upload")
        return redirect("/emp_profile")
    if not allowed_image_file(file.filename):
        flash("Only JPG/JPEG/PNG image files are allowed")
        return redirect("/emp_profile")

    path = "static/profile/" + emp_id + ".jpg"

    file.save(path)

    # update DB
    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    UPDATE employees
    SET profile_image=?
    WHERE emp_id=?
    """,(path,emp_id))

    # face verification
    import face_recognition
    import os

    dataset_path = "dataset/" + emp_id + ".jpg"

    try:

        uploaded = face_recognition.load_image_file(path)
        original = face_recognition.load_image_file(dataset_path)

        enc1 = face_recognition.face_encodings(uploaded)
        enc2 = face_recognition.face_encodings(original)

        if len(enc1)==0:

            msg = "No face detected"
            valid = False

        else:

            result = face_recognition.compare_faces([enc2[0]], enc1[0])

            valid = result[0]

    except:

        valid = False


    if not valid:

        cursor.execute("""
        INSERT INTO notifications(emp_id,message)
        VALUES(?,?)
        """,(emp_id,"Profile picture mismatch. Upload correct face image."))

    conn.commit()
    conn.close()

    return redirect("/emp_profile")

@app.route("/remove_profile_pic/<emp_id>")
def remove_profile_pic(emp_id):
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    UPDATE employees
    SET profile_image=NULL
    WHERE emp_id=?
    """,(emp_id,))

    cursor.execute("""
    INSERT INTO notifications(emp_id,message)
    VALUES(?,?)
    """,(emp_id,"Admin removed incorrect profile photo. Please upload correct face image."))

    conn.commit()
    conn.close()

    return redirect("/admin_dashboard")

@app.route("/reject_profile/<int:id>", methods=["POST"])
def reject_profile(id):

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    # get emp_id for notification
    cursor.execute("""
    SELECT emp_id
    FROM profile_update_requests
    WHERE id=?
    """,(id,))

    emp_id = cursor.fetchone()[0]

    # update status
    cursor.execute("""
    UPDATE profile_update_requests
    SET status='Rejected'
    WHERE id=?
    """,(id,))

    # notification
    cursor.execute("""
    INSERT INTO notifications(emp_id,message)
    VALUES(?,?)
    """,(emp_id,"Your profile update request was rejected"))

    conn.commit()
    conn.close()

    return redirect("/admin_profile_requests")

@app.route("/leave_dashboard")
def leave_dashboard():
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")

    query = """
    SELECT 
        e.emp_id,
        e.name,
        e.role,

        -- ✅ TOTAL FIRST
        SUM(CASE WHEN lb.leave_type='CL' THEN lb.total ELSE 0 END) as CL,
        SUM(CASE WHEN lb.leave_type='SL' THEN lb.total ELSE 0 END) as SL,
        SUM(CASE WHEN lb.leave_type='PL' THEN lb.total ELSE 0 END) as PL,

        -- ✅ USED AFTER
        SUM(CASE WHEN lb.leave_type='CL' THEN lb.used ELSE 0 END) as used_CL,
        SUM(CASE WHEN lb.leave_type='SL' THEN lb.used ELSE 0 END) as used_SL,
        SUM(CASE WHEN lb.leave_type='PL' THEN lb.used ELSE 0 END) as used_PL

    FROM employees e
    LEFT JOIN leave_balance lb 
    ON e.emp_id = lb.emp_id

    GROUP BY e.emp_id
    """

    df = pd.read_sql_query(query, conn)
    conn.close()

    # --------- CHART DATA ----------
    labels = df["name"].tolist()

    used = (df["used_CL"] + df["used_SL"] + df["used_PL"]).tolist()
    remaining = (df["CL"] + df["SL"] + df["PL"]).tolist()

    return render_template(
        "leave_dashboard.html",
        data=df.values.tolist(),
        labels=labels,
        used=used,
        remaining=remaining
    )

@app.route("/add_leave/<emp_id>", methods=["GET","POST"])
def add_leave(emp_id):

    if "admin" not in session:
        return redirect("/login")

    if request.method == "POST":

        leave_type = request.form["leave_type"]
        days = int(request.form["days"])

        conn = sqlite3.connect("database/attendance.db")
        cursor = conn.cursor()

        # ✅ CHECK EXISTING
        cursor.execute("""
            SELECT total FROM leave_balance
            WHERE emp_id=? AND leave_type=?
        """, (emp_id, leave_type))

        row = cursor.fetchone()

        if row:
            # ✅ UPDATE CORRECT TYPE (CL / SL / PL)
            cursor.execute("""
                UPDATE leave_balance
                SET total = total + ?
                WHERE emp_id=? AND leave_type=?
            """, (days, emp_id, leave_type))
        else:
            # ✅ INSERT NEW TYPE (for ML / Medical etc.)
            cursor.execute("""
                INSERT INTO leave_balance (emp_id, leave_type, total, used)
                VALUES (?,?,?,0)
            """, (emp_id, leave_type, days))

        conn.commit()
        conn.close()

        return redirect("/leave_dashboard")

    return render_template("add_leave.html", emp_id=emp_id)

@app.route("/remove_leave/<emp_id>", methods=["GET","POST"])
def remove_leave(emp_id):

    if "admin" not in session:
        return redirect("/login")

    if request.method == "POST":

        leave_type = request.form["leave_type"].strip().upper()
        days = int(request.form["days"])

        conn = sqlite3.connect("database/attendance.db")
        cursor = conn.cursor()

        # 🔍 CHECK CURRENT BALANCE
        cursor.execute("""
            SELECT total FROM leave_balance
            WHERE emp_id=? AND leave_type=?
        """, (emp_id, leave_type))

        row = cursor.fetchone()

        if row:
            current = row[0]

            if current < days:
                return "❌ Cannot remove more than available leave"

            cursor.execute("""
                UPDATE leave_balance
                SET total = total - ?
                WHERE emp_id=? AND leave_type=?
            """, (days, emp_id, leave_type))

        conn.commit()
        conn.close()

        return redirect("/leave_dashboard")

    return render_template("remove_leave.html", emp_id=emp_id)

def auto_credit_leave():

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    from datetime import datetime
    now = datetime.now()

    cursor.execute("""
        SELECT emp_id, leave_type, last_credit_month, last_credit_year 
        FROM leave_balance
    """)

    rows = cursor.fetchall()

    for emp_id, ltype, m, y in rows:

        if m == now.month and y == now.year:
            continue

        if ltype == "CL":
            add = 1
        elif ltype == "SL":
            add = 1
        elif ltype == "PL":
            add = 2
        else:
            add = 0

        cursor.execute("""
        UPDATE leave_balance
        SET total = total + ?,
            last_credit_month=?,
            last_credit_year=?
        WHERE emp_id=? AND leave_type=?
        """, (add, now.month, now.year, emp_id, ltype))

    conn.commit()
    conn.close()

@app.route("/payroll")
def payroll():

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.execute("PRAGMA foreign_keys = ON")

    # employee + attendance
    df = pd.read_sql_query("""

    SELECT 
        e.emp_id,
        e.name,
        e.basic_salary,
        e.hra,
        e.conveyance,
        e.medical,
        e.special_allowance,
        e.pf_percent,
        e.esic_percent,
        e.professional_tax,
        e.bonus_percent,
        IFNULL(SUM(a.total_hours),0) as total_hours

    FROM employees e

    LEFT JOIN attendance a 
        ON e.emp_id = a.emp_id

    GROUP BY e.emp_id

    """, conn)


    # leave days
    leave_df = pd.read_sql_query("""

    SELECT 
        emp_id,

        SUM(
            julianday(to_date) - julianday(from_date) + 1
        ) as leave_days

    FROM leaves

    WHERE status='Approved'

    GROUP BY emp_id

    """, conn)


    conn.close()


    if df.empty:
        return render_template("payroll.html", data=[])


    # merge leave data
    df = df.merge(leave_df, on="emp_id", how="left")


    df["leave_days"] = df["leave_days"].fillna(0)


    # numeric convert
    for col in [
        "basic_salary","hra","conveyance","medical",
        "special_allowance","pf_percent","esic_percent",
        "professional_tax","bonus_percent",
        "total_hours","leave_days"
    ]:

        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)


    # gross
    df["gross"] = (

        df["basic_salary"] +
        df["hra"] +
        df["conveyance"] +
        df["medical"] +
        df["special_allowance"]

    )


    # PF (on basic)
    df["pf"] = df["basic_salary"] * df["pf_percent"] / 100


    # ESIC only if gross <= 21000
    df["esic"] = df.apply(

        lambda x:

        x["gross"] * x["esic_percent"] / 100

        if x["gross"] <= 21000 else 0,

        axis=1

    )


    # PT
    df["pt"] = df["professional_tax"]


    # BONUS on 7000
    df["bonus"] = 7000 * df["bonus_percent"] / 100


    # leave deduction
    TOTAL_DAYS = 30

    df["per_day_salary"] = df["gross"] / TOTAL_DAYS

    df["leave_deduction"] = df["per_day_salary"] * df["leave_days"]


    # net salary
    df["net_salary"] = (

        df["gross"]

        - (

            df["pf"]

            + df["esic"]

            + df["pt"]

            + df["leave_deduction"]

        )

        + df["bonus"]

    )


    # CTC
    df["ctc"] = (

        df["gross"]

        + df["pf"]

        + df["esic"]

        + df["bonus"]

    )


    print("FINAL PAYROLL:\n", df)


    return render_template(

        "payroll.html",

        data=df.to_dict(orient="records")

    )

@app.route("/camera")
def camera():

    if "admin" not in session:
        return redirect("/login")

    return render_template("camera.html")

def calculate_salary(emp):

    basic = emp["basic_salary"]
    hra = emp["hra"]
    conveyance = emp["conveyance"]
    medical = emp["medical"]
    special = emp["special_allowance"]

    gross = basic + hra + conveyance + medical + special

    # PF
    pf = basic * (emp["pf_percent"] / 100)

    # ESIC (only if <= 21000)
    if gross <= 21000:
        esic = gross * (emp["esic_percent"] / 100)
    else:
        esic = 0

    # PT
    pt = emp["professional_tax"]

    # Bonus
    bonus = 7000 * (emp["bonus_percent"] / 100)

    total_deduction = pf + esic + pt
    net_salary = gross - total_deduction

    employer_pf = pf
    employer_esic = gross * 0.0325 if gross <= 21000 else 0

    ctc = gross + employer_pf + employer_esic + bonus

    return {
        "gross": round(gross,2),
        "pf": round(pf,2),
        "esic": round(esic,2),
        "pt": pt,
        "bonus": round(bonus,2),
        "net": round(net_salary,2),
        "ctc": round(ctc,2)
    }

@app.route("/capture/<emp_id>/<int:index>")
def capture(emp_id, index):
    if not is_admin_logged_in():
        return redirect("/login")

    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()

    if ret:
        filename = f"dataset/{emp_id}.jpg"   # ✅ ONLY 1 IMAGE
        cv2.imwrite(filename, frame)

    cap.release()

    return "Image Captured"

@app.route("/capture_image", methods=["POST"])
def capture_image():
    if not is_admin_logged_in():
        return redirect("/login")

    data = request.json

    img_data = data["image"]
    emp_id = data["emp_id"]
    index = int(data["index"])

    # stop after 5 images
    if index >= 5:
        return "DONE"

    # remove header
    img_data = img_data.split(",")[1]

    img_bytes = base64.b64decode(img_data)

    folder = "dataset"

    if not os.path.exists(folder):
        os.makedirs(folder)

    filename = f"{folder}/{emp_id}_{index}.jpg"

    with open(filename, "wb") as f:
        f.write(img_bytes)

    print(f"Saved {filename}")

    return "OK"

@app.route("/train_faces")
def train_faces():
    if not is_admin_logged_in():
        return redirect("/login")

    import face_recognition
    import pickle

    path = "dataset"
    images = []
    ids = []

    for file in os.listdir(path):

        img = cv2.imread(f"{path}/{file}")

        if img is not None:
            images.append(img)
            ids.append(file.split("_")[0])  # emp_id

    encodeList = []

    for img in images:

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        enc = face_recognition.face_encodings(img)

        if len(enc) > 0:
            encodeList.append(enc[0])

    # SAVE ENCODINGS
    with open("encodings.pkl", "wb") as f:
        pickle.dump((encodeList, ids), f)

    return "Training Complete"

@app.route("/generate_qr/<emp_id>")
def generate_qr(emp_id):
    if not is_admin_logged_in():
        return redirect("/login")

    url = f"http://YOUR_IP:5000/mobile_attendance/{emp_id}"

    img = qrcode.make(url)
    path = f"static/qr_{emp_id}.png"
    img.save(path)

    return send_file(path, as_attachment=True)

@app.route("/mobile_attendance/<emp_id>", methods=["GET","POST"])
def mobile_attendance(emp_id):

    if request.method == "POST":

        file = request.files.get("photo")
        if not file or not file.filename:
            return "❌ Invalid image upload", 400
        if not allowed_image_file(file.filename):
            return "❌ Only JPG/JPEG/PNG files are allowed", 400
        path = f"dataset/mobile_{emp_id}.jpg"
        file.save(path)

        markAttendance(emp_id)

        return "✅ Attendance Marked"

    return render_template("mobile_capture.html", emp_id=emp_id)

@app.route("/payslip/<emp_id>")
def payslip(emp_id):

    if "admin" not in session:
        return redirect("/login")

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute(
    "SELECT * FROM employees WHERE emp_id=?",
    (emp_id,)
    )

    emp = cursor.fetchone()

    if not emp:
        return "Employee not found"


    # salary components
    basic = emp["basic_salary"]
    hra = emp["hra"]
    conveyance = emp["conveyance"]
    medical = emp["medical"]
    special = emp["special_allowance"]

    gross = (
        basic
        + hra
        + conveyance
        + medical
        + special
    )


    # deductions
    pf = basic * (emp["pf_percent"] / 100)

    esic = (
        gross * (emp["esic_percent"] / 100)
        if gross <= 21000
        else 0
    )

    pt = emp["professional_tax"]


    # bonus (on 7000 base)
    bonus = 7000 * emp["bonus_percent"] / 100


    # leave days
    cursor.execute("""

    SELECT SUM(
    julianday(to_date) - julianday(from_date) + 1
    )

    FROM leaves

    WHERE emp_id=?
    AND status='Approved'

    """,(emp_id,))


    leave_days = cursor.fetchone()[0]


    if leave_days is None:
        leave_days = 0


    # leave deduction
    TOTAL_DAYS = 30

    per_day_salary = gross / TOTAL_DAYS

    leave_deduction = per_day_salary * leave_days


    # final salary
    total_deduction = (

        pf
        + esic
        + pt
        + leave_deduction

    )


    net = (

        gross
        - total_deduction
        + bonus

    )
    net_words = num2words(round(net), lang='en_IN').title()

    conn.close()


    return render_template(

        "payslip.html",

        emp=emp,

        basic=round(basic,2),
        hra=round(hra,2),
        conveyance=round(conveyance,2),
        medical=round(medical,2),
        special=round(special,2),

        gross=round(gross,2),

        pf=round(pf,2),
        esic=round(esic,2),
        pt=round(pt,2),

        bonus=round(bonus,2),

        leave_days=leave_days,
        leave_deduction=round(leave_deduction,2),

        net=round(net,2),
        net_words=net_words,
        start_date="01-"+datetime.now().strftime("%m-%Y"),
        end_date="30-"+datetime.now().strftime("%m-%Y")

    )

@app.route("/payslip/")
def payslip_error():
    return "⚠️ Employee ID missing in URL"

@app.route("/payslip_pdf/<emp_id>")
def payslip_pdf(emp_id):
    if not is_admin_logged_in():
        return redirect("/login")

    from reportlab.platypus import SimpleDocTemplate, Table, Paragraph, Spacer, Image
    from reportlab.lib.styles import getSampleStyleSheet

    styles = getSampleStyleSheet()

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,))
    emp = cursor.fetchone()
    conn.close()

    if not emp:
        return "Employee not found"

    basic = emp["basic_salary"]
    hra = emp["hra"]

    doc = SimpleDocTemplate(f"payslip_{emp_id}.pdf")
    elements = []

    # ✅ YOUR LOGO FIXED
    elements.append(Image("static/BIT-Logo.png", width=120, height=60))
    elements.append(Spacer(1,10))

    elements.append(Paragraph("<b>Baroda Institute Of Technology</b>", styles["Title"]))
    elements.append(Spacer(1,10))

    elements.append(Paragraph("Salary Payslip", styles["Heading2"]))
    elements.append(Spacer(1,15))

    table = Table([
        ["Component","Amount"],
        ["Basic", basic],
        ["HRA", hra]
    ])

    elements.append(table)

    doc.build(elements)

    return f"Payslip PDF generated for {emp_id}"

@app.route("/calendar", methods=["GET", "POST"])
def calendar():
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    emp_id = None
    data = []
    employees = []
    leave_dates = []
    holidays = {}          # date -> holiday name

    # Load all employees for dropdown
    cursor.execute("SELECT emp_id, name FROM employees ORDER BY name")
    employees = [dict(row) for row in cursor.fetchall()]

    if request.method == "POST":
        emp_id = request.form.get("emp_id")
        
        if emp_id:
            # Fetch attendance records
            cursor.execute("""
                SELECT date, status, in_time, out_time, total_hours 
                FROM attendance 
                WHERE emp_id=?
                ORDER BY date
            """, (emp_id,))
            data = [dict(row) for row in cursor.fetchall()]

            # Fetch Approved Leaves
            cursor.execute("""
                SELECT from_date, to_date 
                FROM leaves 
                WHERE emp_id=? AND status='Approved'
            """, (emp_id,))
            
            leave_rows = cursor.fetchall()
            for row in leave_rows:
                start = datetime.strptime(row["from_date"], "%Y-%m-%d")
                end = datetime.strptime(row["to_date"], "%Y-%m-%d")
                current = start
                while current <= end:
                    leave_dates.append(current.strftime("%Y-%m-%d"))
                    current += timedelta(days=1)

            # Fetch Holidays (from holidays table)
            cursor.execute("SELECT date, name FROM holidays")
            for row in cursor.fetchall():
                holidays[row["date"]] = row["name"]

    conn.close()

    return render_template(
        "calendar.html",
        data=data,
        emp_id=emp_id,
        employees=employees,
        leave_dates=leave_dates,
        holidays=holidays
    )

@app.route("/add_holiday", methods=["POST"])
def add_holiday():
    if not is_admin_logged_in():
        return redirect("/login")

    date = request.form["date"]
    name = request.form["name"]

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("INSERT INTO holidays(date,name) VALUES(?,?)",(date,name))

    conn.commit()
    conn.close()

    return redirect("/calendar")

def calculate_hours(in_time, out_time):

    try:
        fmt = "%H:%M:%S"
        in_time = datetime.strptime(in_time, fmt)
        out_time = datetime.strptime(out_time, fmt)

        diff = out_time - in_time

        if diff.total_seconds() < 0:
            return 0

        return round(diff.total_seconds() / 3600, 2)

    except:
        return 0

def carry_forward_leave():

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    from datetime import datetime
    current_year = datetime.now().year

    cursor.execute("""
        SELECT emp_id, leave_type, total, last_credit_year 
        FROM leave_balance
    """)

    rows = cursor.fetchall()

    for emp_id, ltype, total, last_year in rows:

        if last_year == current_year:
            continue

        # Max carry forward rules
        if ltype == "PL":
            max_limit = 30
        elif ltype == "CL":
            max_limit = 12
        elif ltype == "SL":
            max_limit = 12
        else:
            max_limit = total

        new_total = min(total, max_limit)

        cursor.execute("""
            UPDATE leave_balance
            SET total=?, last_credit_year=?
            WHERE emp_id=? AND leave_type=?
        """, (new_total, current_year, emp_id, ltype))

    conn.commit()
    conn.close()

@app.route("/emp_profile")
def emp_profile():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,))
    emp = cursor.fetchone()

    cursor.execute("""
    SELECT status,request_date
    FROM profile_update_requests
    WHERE emp_id=?
    ORDER BY id DESC
    LIMIT 1
    """,(emp_id,))

    request_status = cursor.fetchone()

    conn.close()

    return render_template(
    "emp_profile.html",
    emp=emp,
    request_status=request_status
    )

@app.route("/edit_profile", methods=["GET","POST"])
def edit_profile():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    if request.method == "POST":

        cursor.execute("""
        INSERT INTO profile_update_requests(
        emp_id,email,phone,address,request_date
        )
        VALUES(?,?,?,?,date('now'))
        """,(

        emp_id,
        request.form["email"],
        request.form["phone"],
        request.form["address"]

        ))

        conn.commit()

        msg = "Request sent to Admin for approval"

    else:
        msg = ""

    cursor.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,))
    emp = cursor.fetchone()

    conn.close()

    return render_template("edit_profile.html", emp=emp, msg=msg)

@app.route("/emp_dashboard")
def emp_dashboard():

    # ---------------- SESSION CHECK ----------------
    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # ---------------- EMPLOYEE NAME ----------------
    cursor.execute(
        "SELECT name FROM employees WHERE emp_id=?",
        (emp_id,)
    )

    emp_data = cursor.fetchone()
    emp_name = emp_data["name"] if emp_data else emp_id

    # ---------------- FORMAT HOURS ----------------
    def format_hours(hours):

        if not hours:
            return "00:00 hrs"

        h = int(hours)
        m = int((hours - h) * 60)

        return f"{h:02d}:{m:02d} hrs"


    # ---------------- ATTENDANCE ----------------
    cursor.execute("""
        SELECT
            date,
            status,
            total_hours,
            in_time,
            out_time
        FROM attendance
        WHERE emp_id=?
        ORDER BY date DESC
    """, (emp_id,))

    attendance_raw = cursor.fetchall()

    attendance = []

    for row in attendance_raw:

        r = dict(row)

        r["formatted_hours"] = format_hours(r["total_hours"])

        attendance.append(r)


    # ---------------- TODAY IN TIME ----------------
    today = datetime.now().strftime("%Y-%m-%d")

    cursor.execute("""
        SELECT in_time
        FROM attendance
        WHERE emp_id=? AND date=?
    """, (emp_id, today))

    today_data = cursor.fetchone()

    in_time_str = None

    if today_data and today_data["in_time"]:

        in_time_str = today_data["in_time"]


    # ---------------- LEAVES ----------------
    cursor.execute("""
        SELECT
            id,
            from_date,
            to_date,
            leave_type,
            status
        FROM leaves
        WHERE emp_id=?
        ORDER BY id DESC
    """, (emp_id,))

    leaves_raw = cursor.fetchall()

    leaves = []

    for row in leaves_raw:

        leaves.append(dict(row))


    # ---------------- LEAVE BALANCE ----------------
    cursor.execute("""
        SELECT
            leave_type,
            total,
            used
        FROM leave_balance
        WHERE emp_id=?
    """, (emp_id,))

    leave_balance_raw = cursor.fetchall()

    leave_balance = []

    for row in leave_balance_raw:

        leave_balance.append(dict(row))


    # ---------------- HOLIDAYS ----------------
    cursor.execute("""
        SELECT
            date,
            name
        FROM holidays
    """)

    holidays_raw = cursor.fetchall()

    holidays = {}

    for row in holidays_raw:

        holidays[row["date"]] = row["name"]


    conn.close()


    # ---------------- SUMMARY COUNTS ----------------
    total_present = len(
        [a for a in attendance
         if a["status"] in ["Present", "Full Day"]]
    )

    total_late = len(
        [a for a in attendance
         if a["status"] == "Late"]
    )

    total_absent = len(
        [a for a in attendance
         if a["status"] == "Absent"]
    )

    total_leaves = len(
        [l for l in leaves
         if l["status"] == "Approved"]
    )


    # ---------------- RETURN TEMPLATE ----------------
    return render_template(

        "emp_dashboard.html",

        emp_name=emp_name,

        attendance=attendance,

        leaves=leaves,

        holidays=holidays,

        leave_balance=leave_balance,

        in_time=in_time_str,

        total_present=total_present,

        total_late=total_late,

        total_absent=total_absent,

        total_leaves=total_leaves
    )

@app.route("/emp_logout")
def emp_logout():
    session.clear()
    return redirect("/")

@app.route("/notifications")
def notifications():

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT id, emp_id, message, status, created_on
    FROM notifications
    ORDER BY created_on DESC
    """)

    notes = cursor.fetchall()

    conn.close()

    return render_template("notifications.html", notes=notes)

@app.route("/change_password", methods=["GET","POST"])
def change_password():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]
    msg = ""

    if request.method == "POST":

        current = request.form["current_password"]
        new = request.form["new_password"]
        confirm = request.form["confirm_password"]

        if new != confirm:
            msg = "❌ New & Confirm password not match"
            return render_template("change_password.html", msg=msg)

        conn = get_db()
        cursor = conn.cursor()

        cursor.execute("SELECT password FROM employees WHERE emp_id=?", (emp_id,))
        row = cursor.fetchone()

        if not row or row["password"] != current:
            msg = "❌ Current Password Incorrect"

        else:
            cursor.execute("""
            UPDATE employees SET password=? WHERE emp_id=?
            """, (new, emp_id))

            conn.commit()
            msg = "✅ Password Updated Successfully"

        conn.close()

    return render_template("change_password.html", msg=msg)

@app.route("/forgot_password", methods=["GET","POST"])
def forgot_password():

    msg = ""

    if request.method == "POST":

        emp_id = request.form["emp_id"]
        image_path = f"dataset/{emp_id}.jpg"

        if not os.path.exists(image_path):
            msg = "❌ Employee not found"
            return render_template("forgot_password.html", msg=msg)

        session["reset_emp"] = emp_id
        session.pop("prev_x", None)
        session["verify_frame_count"] = 0
        return render_template("face_verify.html")

    return render_template("forgot_password.html", msg=msg)

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


def smile_ratio(landmarks):
    top_lip = landmarks.get("top_lip", [])
    bottom_lip = landmarks.get("bottom_lip", [])

    if len(top_lip) < 10 or len(bottom_lip) < 10:
        return 0.0

    lip_width = dist.euclidean(top_lip[0], top_lip[6])
    lip_open = dist.euclidean(top_lip[9], bottom_lip[9]) + 1e-6
    return lip_width / lip_open


@app.route("/face_verify_live", methods=["POST"])
def face_verify_live():

    emp_id = session.get("reset_emp")
    if not emp_id:
        return jsonify({"status": "session_expired"})

    image_path = f"dataset/{emp_id}.jpg"
    if not os.path.exists(image_path):
        return jsonify({"status": "no_face"})

    image_mtime = os.path.getmtime(image_path)
    cache_entry = known_face_cache.get(emp_id)
    known_encoding = None

    if cache_entry and cache_entry.get("mtime") == image_mtime:
        known_encoding = cache_entry.get("encoding")

    if known_encoding is None:
        known_img = face_recognition.load_image_file(image_path)
        known_encodings = face_recognition.face_encodings(known_img)

        if not known_encodings:
            return jsonify({"status": "not_match"})

        known_encoding = known_encodings[0]
        known_face_cache[emp_id] = {
            "mtime": image_mtime,
            "encoding": known_encoding
        }

    data = request.json["image"]
    img_data = base64.b64decode(data.split(',')[1])

    np_img = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"status": "no_face"})

    session["verify_frame_count"] = session.get("verify_frame_count", 0) + 1

    # Smaller frame and no upsample make detection much faster.
    small_frame = cv2.resize(frame, (0, 0), fx=0.45, fy=0.45)
    rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    faces = face_recognition.face_locations(rgb, number_of_times_to_upsample=0, model="hog")
    encodings = face_recognition.face_encodings(rgb, faces)

    if not faces or not encodings:
        return jsonify({"status": "no_face"})

    match = face_recognition.compare_faces([known_encoding], encodings[0], tolerance=0.58)

    if not match[0]:
        return jsonify({"status": "not_match"})

    landmarks_list = face_recognition.face_landmarks(rgb, [faces[0]])

    blink_detected = False
    smile_detected = False

    if landmarks_list:
        landmarks = landmarks_list[0]

        left_eye = landmarks.get("left_eye")
        right_eye = landmarks.get("right_eye")

        if left_eye and right_eye and len(left_eye) >= 6 and len(right_eye) >= 6:
            ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
            if ear < 0.23:
                blink_detected = True

        if smile_ratio(landmarks) > 2.8:
            smile_detected = True

    movement_detected = False

    if "prev_x" not in session:
        session["prev_x"] = faces[0][3]

    current_x = faces[0][3]

    if abs(current_x - session["prev_x"]) > 8:
        movement_detected = True

    session["prev_x"] = current_x

    if blink_detected or movement_detected or smile_detected:
        return jsonify({"status": "success"})

    return jsonify({
        "status": "try_again",
        "blink": blink_detected,
        "move": movement_detected,
        "smile": smile_detected
    })


@app.route("/verify_otp", methods=["POST"])
def verify_otp():

    user_otp = request.form["otp"]

    if "reset_otp" in session and user_otp == session["reset_otp"]:
        return render_template("reset_password.html")

    return render_template("verify_otp.html", msg="❌ Invalid OTP")

@app.route("/reset_password", methods=["GET","POST"])
def reset_password():

    if request.method == "POST":

        new_pass = request.form["password"]
        emp_id = session.get("reset_emp")

        conn = sqlite3.connect("database/attendance.db")
        cursor = conn.cursor()

        cursor.execute("""
        UPDATE employees SET password=? WHERE emp_id=?
        """, (new_pass, emp_id))

        conn.commit()
        conn.close()

        flash("✅ Password Updated Successfully. Please login.")
        return redirect(url_for("login"))   # 🔥 Redirect here

    return render_template("reset_password.html")

@app.route("/profile")
def profile():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,))
    emp = cursor.fetchone()

    conn.close()

    return render_template("profile.html", emp=emp)

@app.route("/emp_report")
def emp_report():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    conn = sqlite3.connect("database/attendance.db")
    df = pd.read_sql_query(
        f"SELECT * FROM attendance WHERE emp_id='{emp_id}'",
        conn
    )

    file = f"{emp_id}_report.xlsx"
    df.to_excel(file, index=False)

    conn.close()

    return send_file(file, as_attachment=True)

@app.route("/emp_apply_leave", methods=["POST"])
def emp_apply_leave():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    from_date = request.form["from_date"]
    to_date = request.form["to_date"]
    leave_type = request.form["leave_type"]
    reason = request.form["reason"]

    from datetime import datetime

    # calculate total leave days
    days = (
        datetime.strptime(to_date,"%Y-%m-%d")
        -
        datetime.strptime(from_date,"%Y-%m-%d")
    ).days + 1

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    # ✅ INSERT LEAVE
    cursor.execute("""
        INSERT INTO leaves(
            emp_id,
            from_date,
            to_date,
            reason,
            leave_type,
            status
        )
        VALUES(?,?,?,?,?, 'Pending')
    """,(emp_id,from_date,to_date,reason,leave_type))

    # ✅ GET LEAVE ID
    leave_id = cursor.lastrowid

    # ✅ INSERT REQUEST WITH ref_id
    cursor.execute("""
        INSERT INTO requests (emp_id, type, message, ref_id)
        VALUES (?, ?, ?, ?)
    """, (
        emp_id,
        "Leave Request",
        f"{leave_type} leave applied from {from_date} to {to_date} ({days} days)",
        leave_id   # 👈 THIS IS KEY
    ))

    conn.commit()
    conn.close()

    return redirect("/emp_dashboard")

@app.route("/cancel_leave/<int:leave_id>")
def cancel_leave(leave_id):

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT leave_type, status, from_date, to_date
    FROM leaves
    WHERE id=? AND emp_id=?
    """,(leave_id,emp_id))

    leave = cursor.fetchone()

    if leave:

        leave_type = leave[0]
        status = leave[1]

        from datetime import datetime

        days = (
            datetime.strptime(leave[3],"%Y-%m-%d")
            -
            datetime.strptime(leave[2],"%Y-%m-%d")
        ).days + 1

        cursor.execute("""
        UPDATE leaves
        SET status='Cancelled'
        WHERE id=?
        """,(leave_id,))

        if status == "Approved":

            cursor.execute("""
            UPDATE leave_balance
            SET used = used - ?
            WHERE emp_id=? AND leave_type=?
            """,(days,emp_id,leave_type))


    conn.commit()
    conn.close()

    return redirect("/emp_dashboard")

@app.route("/confirm_cancel/<int:leave_id>")
def confirm_cancel(leave_id):

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT leave_type, status, from_date, to_date
    FROM leaves
    WHERE id=? AND emp_id=?
    """,(leave_id,emp_id))

    leave = cursor.fetchone()

    if leave:

        leave_type = leave[0]
        status = leave[1]

        from datetime import datetime

        days = (
            datetime.strptime(leave[3],"%Y-%m-%d")
            -
            datetime.strptime(leave[2],"%Y-%m-%d")
        ).days + 1

        # cancel leave
        cursor.execute("""
        UPDATE leaves
        SET status='Cancelled'
        WHERE id=?
        """,(leave_id,))

        # return leave balance if already approved
        if status == "Approved":

            cursor.execute("""
            UPDATE leave_balance
            SET used = used - ?
            WHERE emp_id=? AND leave_type=?
            """,(days,emp_id,leave_type))

        # notification
        cursor.execute("""
        INSERT INTO notifications(emp_id,message)
        VALUES(?,?)
        """,(emp_id,"Your leave cancelled successfully"))

    conn.commit()
    conn.close()

    return redirect("/emp_dashboard")

@app.route("/admin_cancel_leave/<int:leave_id>")
def admin_cancel_leave(leave_id):

    if "admin" not in session:
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("""
    SELECT emp_id, leave_type, from_date, to_date
    FROM leaves
    WHERE id=?
    """,(leave_id,))

    leave = cursor.fetchone()

    if leave:

        emp_id = leave[0]
        leave_type = leave[1]
        from_date = leave[2]
        to_date = leave[3]

        from datetime import datetime

        days = (
            datetime.strptime(to_date,"%Y-%m-%d")
            -
            datetime.strptime(from_date,"%Y-%m-%d")
        ).days + 1

        # cancel leave
        cursor.execute("""
        UPDATE leaves
        SET status='Cancelled'
        WHERE id=?
        """,(leave_id,))

        # return leave balance
        cursor.execute("""
        UPDATE leave_balance
        SET used = used - ?
        WHERE emp_id=? AND leave_type=?
        """,(days,emp_id,leave_type))


        cursor.execute("""
        INSERT INTO notifications(emp_id,message)
        VALUES(?,?)
        """,(emp_id,"Admin cancelled your leave"))

    conn.commit()
    conn.close()

    return redirect("/leave")

@app.route("/admin_verify", methods=["GET", "POST"])
def admin_verify():

    msg = ""

    if request.method == "POST":
        client_ip = get_client_ip()
        if is_login_rate_limited(client_ip):
            msg = "Too many failed attempts. Please try again in 5 minutes."
            return render_template("admin_verify.html", msg=msg)

        username = request.form["username"]
        password = request.form["password"]

        if verify_admin_credentials(username, password):
            session["admin"] = "admin"
            session["admin_access"] = True
            session.permanent = True
            clear_login_failures(client_ip)
            return redirect("/register")

        else:
            record_login_failure(client_ip)
            msg = "❌ Only Admin Allowed!"

    return render_template("admin_verify.html", msg=msg)

@app.route("/admin_logout")
def admin_logout():
    session.pop("admin_access", None)
    session.pop("admin", None)
    return redirect("/login")

def format_hours(hours):
    if hours:
        h = int(hours)
        m = int((hours - h) * 60)
        return f"{h:02d}:{m:02d} hrs"
    return "-"

@app.route("/emp_profile_update", methods=["POST"])
def emp_profile_update():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    name = request.form["name"]
    email = request.form["email"]

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    # ✅ UPDATE PROFILE
    cursor.execute("""
        UPDATE employees
        SET name=?, email=?
        WHERE emp_id=?
    """, (name, email, emp_id))

    # ✅ ADD THIS HERE (AUTO NOTIFICATION)
    cursor.execute("""
        INSERT INTO requests (emp_id, type, message)
        VALUES (?, ?, ?)
    """, (
        emp_id,
        "Profile Update",
        "Employee updated profile details"
    ))

    conn.commit()
    conn.close()

    return redirect("/emp_dashboard")

@app.route("/request_time_correction", methods=["POST"])
def request_time_correction():

    if "emp" not in session:
        return redirect("/login")

    emp_id = session["emp"]

    date = request.form["date"]
    new_in = request.form["in_time"]
    new_out = request.form["out_time"]

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    # (Optional) save correction request in table
    # OR directly just notify admin

    # ✅ ADD THIS HERE
    cursor.execute("""
        INSERT INTO requests (emp_id, type, message)
        VALUES (?, ?, ?)
    """, (
        emp_id,
        "Time Correction",
        f"Requested time correction for {date} ({new_in} - {new_out})"
    ))

    conn.commit()
    conn.close()

    return redirect("/emp_dashboard")

@app.route("/admin_notifications")
def admin_notifications():
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM requests ORDER BY id DESC")
    notes = cursor.fetchall()

    conn.close()

    return render_template("notifications.html", notes=notes)

@app.route("/approve_notification/<int:id>", methods=["POST"])
def approve_notification(id):
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    # get ref_id (leave_id)
    cursor.execute("SELECT ref_id FROM requests WHERE id=?", (id,))
    data = cursor.fetchone()

    if data and data[0]:
        leave_id = data[0]

        cursor.execute("""
            UPDATE leaves
            SET status='Approved'
            WHERE id=?
        """, (leave_id,))

    # update request
    cursor.execute("""
        UPDATE requests
        SET status='Approved'
        WHERE id=?
    """, (id,))

    conn.commit()
    conn.close()

    return redirect("/admin_notifications")

@app.route("/reject_notification/<int:id>", methods=["POST"])
def reject_notification(id):
    if not is_admin_logged_in():
        return redirect("/login")

    conn = sqlite3.connect("database/attendance.db")
    cursor = conn.cursor()

    cursor.execute("SELECT ref_id FROM requests WHERE id=?", (id,))
    data = cursor.fetchone()

    if data and data[0]:
        leave_id = data[0]

        cursor.execute("""
            UPDATE leaves
            SET status='Rejected'
            WHERE id=?
        """, (leave_id,))

    # update request
    cursor.execute("""
        UPDATE requests
        SET status='Rejected'
        WHERE id=?
    """, (id,))

    conn.commit()
    conn.close()

    return redirect("/admin_notifications")

if __name__ == "__main__":
    app.run(
        host=os.getenv("FLASK_HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1"
    )
