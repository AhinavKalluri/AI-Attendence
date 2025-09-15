import os
import io
import csv
import json
import base64
from datetime import datetime, timedelta
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, send_file, flash
import firebase_admin
from firebase_admin import credentials, firestore
import face_recognition

# ---------------------------
# Configuration
# ---------------------------
app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'your_super_secret_key')
app_id = os.environ.get('__app_id', 'default-app-id')

# ---------------------------
# Firebase Initialization
# ---------------------------
db = None
try:
    firebase_config_raw = os.environ.get('__firebase_config', None)
    if not firebase_config_raw:
        raise ValueError("Firebase config environment variable '__firebase_config' is missing.")

    # If the env contains JSON text, load it; if it points to a filepath, use that
    try:
        firebase_config = json.loads(firebase_config_raw)
        cred = credentials.Certificate(firebase_config)
    except json.JSONDecodeError:
        # assume it's a path to a service-account json file
        cred = credentials.Certificate(firebase_config_raw)

    firebase_admin.initialize_app(cred)
    db = firestore.client()
    print("Firebase initialized successfully.")
except Exception as e:
    print(f"Warning: Firebase initialization failed: {e}\nThe app will not be able to persist data to Firestore.")
    db = None

# ---------------------------
# Face recognition helper
# ---------------------------
def get_face_encodings(image_data):
    """
    Given raw image bytes, return (face_locations, face_encodings).
    On error, returns (None, []).
    """
    try:
        image = face_recognition.load_image_file(io.BytesIO(image_data))
        face_locations = face_recognition.face_locations(image)
        if not face_locations:
            return None, []
        face_encodings = face_recognition.face_encodings(image, face_locations)
        return face_locations, face_encodings
    except Exception as e:
        print(f"Error in face recognition: {e}")
        return None, []

# ---------------------------
# Firestore helpers (safe if db is None)
# ---------------------------
def get_class_doc_ref(class_id):
    if db is None:
        return None
    return db.collection('artifacts').document(app_id).collection('public').document('data').collection('classes').document(class_id)

def get_students_collection_ref(class_id):
    class_ref = get_class_doc_ref(class_id)
    if class_ref is None:
        return None
    return class_ref.collection('students')

def get_attendance_collection_ref(class_id):
    class_ref = get_class_doc_ref(class_id)
    if class_ref is None:
        return None
    return class_ref.collection('attendance')

# ---------------------------
# Routes: Auth & Home
# ---------------------------
@app.route('/')
def index():
    if 'class_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login():
    class_id = request.form.get('class_id', '').strip()
    password = request.form.get('password', '')

    if not class_id or not password:
        return render_template('login.html', error='Provide class ID and password.')

    class_doc_ref = get_class_doc_ref(class_id)
    if class_doc_ref is None:
        return render_template('login.html', error='Server DB not configured.')

    class_doc = class_doc_ref.get()
    if class_doc.exists and class_doc.to_dict().get('password') == password:
        session['class_id'] = class_id
        flash('Login successful!', 'success')
        return redirect(url_for('dashboard'))
    else:
        return render_template('login.html', error='Invalid Class ID or password.')

@app.route('/create_class', methods=['POST'])
def create_class():
    class_id = request.form.get('class_id', '').strip()
    password = request.form.get('password', '')

    if not class_id or not password:
        return render_template('login.html', error='Provide class ID and password.')

    if '/' in class_id or '.' in class_id:
        return render_template('login.html', error='Class ID cannot contain "/" or "."')

    class_doc_ref = get_class_doc_ref(class_id)
    if class_doc_ref is None:
        return render_template('login.html', error='Server DB not configured.')

    if class_doc_ref.get().exists:
        return render_template('login.html', error='Class ID already exists.')
    else:
        class_doc_ref.set({'password': password, 'created_at': datetime.utcnow().isoformat()})
        session['class_id'] = class_id
        flash('Class created successfully!', 'success')
        return redirect(url_for('dashboard'))

@app.route('/logout')
def logout():
    session.pop('class_id', None)
    flash('Logged out.', 'success')
    return redirect(url_for('index'))

# ---------------------------
# Dashboard
# ---------------------------
@app.route('/dashboard')
def dashboard():
    if 'class_id' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']
    today = datetime.utcnow().strftime('%Y-%m-%d')

    summary = None
    att_ref = get_attendance_collection_ref(class_id)
    if att_ref is not None:
        doc = att_ref.document(today).get()
        if doc.exists:
            data = doc.to_dict()
            records = data.get('records', [])
            total_students = len(records)
            present_count = sum(1 for r in records if r.get('isPresent'))
            summary = {
                'date': today,
                'total': total_students,
                'present': present_count,
                'absent': total_students - present_count
            }

    # Render dashboard.html (matching your earlier template)
    return render_template('dashboard.html', class_id=class_id, summary=summary)

# ---------------------------
# Manage Students
# ---------------------------
@app.route('/manage_students')
def manage_students():
    if 'class_id' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']

    students = []
    students_ref = get_students_collection_ref(class_id)
    if students_ref is not None:
        for doc in students_ref.stream():
            d = doc.to_dict()
            # ensure doc contains id and photo_base64 etc.
            students.append({'id': doc.id, **d})

    return render_template('manage_students.html', student_list=students)

@app.route('/add_student', methods=['POST'])
def add_student():
    if 'class_id' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']

    name = request.form.get('name', '').strip()
    student_id = request.form.get('student_id', '').strip()
    photo = request.files.get('photo')

    if not (name and student_id and photo):
        flash('All fields required.', 'error')
        return redirect(url_for('manage_students'))

    students_ref = get_students_collection_ref(class_id)
    if students_ref is None:
        flash('DB not configured.', 'error')
        return redirect(url_for('manage_students'))

    # Check duplicate student_id
    existing = students_ref.where('student_id', '==', student_id).limit(1).stream()
    if any(existing):
        flash('Student with this ID already exists.', 'error')
        return redirect(url_for('manage_students'))

    image_data = photo.read()
    _, face_encodings = get_face_encodings(image_data)
    if not face_encodings:
        flash('No face detected in the photo. Please try another photo.', 'error')
        return redirect(url_for('manage_students'))

    student_data = {
        'name': name,
        'student_id': student_id,
        'photo_base64': base64.b64encode(image_data).decode('utf-8'),
        'face_encoding': face_encodings[0].tolist(),
        'created_at': datetime.utcnow().isoformat()
    }

    students_ref.add(student_data)
    flash(f'Student {name} added.', 'success')
    return redirect(url_for('manage_students'))

@app.route('/update_student/<student_doc_id>', methods=['POST'])
def update_student(student_doc_id):
    if 'class_id' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']
    students_ref = get_students_collection_ref(class_id)
    if students_ref is None:
        flash('DB not configured.', 'error')
        return redirect(url_for('manage_students'))

    student_ref = students_ref.document(student_doc_id)
    update_data = {}

    new_name = request.form.get('name')
    new_student_id = request.form.get('student_id')
    if new_name:
        update_data['name'] = new_name.strip()
    if new_student_id:
        update_data['student_id'] = new_student_id.strip()

    if 'photo' in request.files and request.files['photo'].filename != '':
        photo = request.files['photo']
        image_data = photo.read()
        _, face_encodings = get_face_encodings(image_data)
        if not face_encodings:
            flash('No face detected in the new photo.', 'error')
            return redirect(url_for('manage_students'))
        update_data['photo_base64'] = base64.b64encode(image_data).decode('utf-8')
        update_data['face_encoding'] = face_encodings[0].tolist()

    if update_data:
        student_ref.update(update_data)
        flash('Student updated.', 'success')
    return redirect(url_for('manage_students'))

@app.route('/delete_student/<student_doc_id>', methods=['POST'])
def delete_student(student_doc_id):
    if 'class_id' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']
    students_ref = get_students_collection_ref(class_id)
    if students_ref is None:
        flash('DB not configured.', 'error')
        return redirect(url_for('manage_students'))

    students_ref.document(student_doc_id).delete()
    flash('Student deleted.', 'success')
    return redirect(url_for('manage_students'))

# ---------------------------
# Attendance: view, process, save
# ---------------------------
@app.route('/take_attendance')
def take_attendance():
    if 'class_id' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']

    students = []
    students_ref = get_students_collection_ref(class_id)
    if students_ref is not None:
        for doc in students_ref.stream():
            d = doc.to_dict()
            students.append({'id': doc.id, **d})

    # Prepare known_face_encodings & known_student_ids in parallel lists
    known_face_encodings = [np.array(s['face_encoding']) for s in students if 'face_encoding' in s]
    known_student_ids = [s['student_id'] for s in students if 'face_encoding' in s]

    # Render the take_attendance.html template (attendance upload + results area)
    return render_template('take_attendance.html', students=students, known_student_ids=known_student_ids)

@app.route('/process_attendance', methods=['POST'])
def process_attendance():
    if 'class_id' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']

    classroom_photo = request.files.get('classroom_photo')
    if not classroom_photo:
        flash('No photo uploaded.', 'error')
        return redirect(url_for('take_attendance'))

    image_data = classroom_photo.read()
    face_locations, face_encodings = get_face_encodings(image_data)
    if not face_encodings:
        flash('No faces detected in the photo.', 'error')
        return redirect(url_for('take_attendance'))

    # load students
    students = []
    students_ref = get_students_collection_ref(class_id)
    if students_ref is not None:
        for doc in students_ref.stream():
            d = doc.to_dict()
            students.append({'id': doc.id, **d})

    known_face_encodings = [np.array(s['face_encoding']) for s in students if 'face_encoding' in s]
    known_student_ids = [s['student_id'] for s in students if 'face_encoding' in s]
    # map index -> student object for quick look-up
    idx_to_student = {i: s for i, s in enumerate([s for s in students if 'face_encoding' in s])}

    present_students = set()
    for enc in face_encodings:
        if len(known_face_encodings) == 0:
            continue
        matches = face_recognition.compare_faces(known_face_encodings, enc)
        face_distances = face_recognition.face_distance(known_face_encodings, enc)
        best_idx = int(np.argmin(face_distances))
        # threshold (0.6 is typical; adjust as needed)
        if matches[best_idx] and face_distances[best_idx] < 0.6:
            sid = known_student_ids[best_idx]
            present_students.add(sid)

    attendance_results = []
    for s in students:
        is_present = s.get('student_id') in present_students
        attendance_results.append({
            'name': s.get('name'),
            'student_id': s.get('student_id'),
            'is_present': is_present
        })

    # store temporarily in session for manual confirmation
    session['attendance_results'] = attendance_results
    # re-pass students for template
    return render_template('take_attendance.html', attendance_results=attendance_results, students=students)

@app.route('/save_attendance', methods=['POST'])
def save_attendance():
    if 'class_id' not in session or 'attendance_results' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']
    attendance_from_session = session.pop('attendance_results')

    final_records = []
    for student in attendance_from_session:
        # checkbox value will be 'on' when present
        is_present_str = request.form.get(f"present_{student['student_id']}")
        is_present = is_present_str == 'on'
        final_records.append({
            'studentId': student['student_id'],
            'name': student['name'],
            'isPresent': is_present,
            'timestamp': datetime.utcnow().isoformat()
        })

    today = datetime.utcnow().strftime('%Y-%m-%d')
    att_ref = get_attendance_collection_ref(class_id)
    if att_ref is None:
        flash('DB not configured; attendance not saved.', 'error')
        return redirect(url_for('dashboard'))

    # Save the day's attendance as a single document whose id is the date (YYYY-MM-DD)
    att_ref.document(today).set({'records': final_records}, merge=True)
    flash('Attendance saved successfully!', 'success')
    return redirect(url_for('dashboard'))

# ---------------------------
# Reports (CSV)
# ---------------------------
@app.route('/download_report/<period>')
def download_report(period):
    if 'class_id' not in session:
        return redirect(url_for('index'))
    class_id = session['class_id']

    att_ref = get_attendance_collection_ref(class_id)
    students_ref = get_students_collection_ref(class_id)
    if att_ref is None or students_ref is None:
        return "DB not configured", 500

    today = datetime.utcnow()
    if period == 'daily':
        start_date = today
    elif period == 'weekly':
        start_date = today - timedelta(days=today.weekday())  # monday of this week
    elif period == 'monthly':
        start_date = today.replace(day=1)
    else:
        return "Invalid period", 400

    # Build CSV in-memory
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Date', 'Student Name', 'Student ID', 'Status'])

    # Get lookup of all students (student_id -> name)
    all_students = {}
    for sdoc in students_ref.stream():
        sd = sdoc.to_dict()
        all_students[sd.get('student_id')] = sd.get('name')

    # iterate attendance docs and select those in the date range
    for doc in att_ref.stream():
        doc_date_str = doc.id  # expected YYYY-MM-DD
        try:
            doc_date = datetime.strptime(doc_date_str, '%Y-%m-%d')
        except Exception:
            # skip unexpected document ids
            continue
        if doc_date >= start_date.replace(hour=0, minute=0, second=0, microsecond=0) and doc_date <= today:
            data = doc.to_dict()
            records = data.get('records', [])
            for rec in records:
                writer.writerow([
                    doc_date_str,
                    rec.get('name', all_students.get(rec.get('studentId'), 'Unknown')),
                    rec.get('studentId'),
                    'Present' if rec.get('isPresent') else 'Absent'
                ])

    output.seek(0)
    csv_bytes = output.getvalue().encode('utf-8')
    return send_file(io.BytesIO(csv_bytes),
                     mimetype='text/csv',
                     download_name=f'{class_id}_{period}_report.csv')

if __name__ == '__main__':
    app.run(debug=True)
