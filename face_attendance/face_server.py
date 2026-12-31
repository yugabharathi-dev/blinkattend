"""
BlinkAttend: face recognition server
====================================
Waits for the ESP32 button (through Firebase), opens the webcam, recognises
the students and saves their attendance after a blink.

  - The current class is found from the timetable
  - 2 of the last 3 checks must agree on the student
  - A photo held to the camera is not marked (blink check, face_engine.py)
  - When a class ends, students without attendance get "Absent"

Needs serviceAccount.json in this folder. See README.md.
"""

import face_recognition
import cv2
import firebase_admin
from firebase_admin import credentials, db
import numpy as np
from face_engine import FaceEngine, LiveFaces
import os, time, sys, re, threading, base64, json, socket

# Emoji prints must never crash the server on a console that can't show them
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

# Two servers at once fight over the camera, so allow only one
if __name__ == "__main__":
    _only_one = socket.socket()
    try:
        _only_one.bind(("127.0.0.1", 47653))
    except OSError:
        print("❌ Face server is ALREADY RUNNING in another window. Close that one first.")
        sys.exit(1)

# ─────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
SERVICE_ACCOUNT = os.path.join(BASE_DIR, "serviceAccount.json")
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
FIREBASE_URL    = "https://YOUR-PROJECT-default-rtdb.firebaseio.com"   # ★ your database address

# ─────────────────────────────────────────────
#  ★ TUNABLE SETTINGS — change only these ★
# ─────────────────────────────────────────────

# Face match tolerance
# 0.42 = very strict (must look exactly like photo)
# 0.52 = balanced    (allows angle, lighting, expression changes)
# 0.60 = loose       (may accept wrong people)
# Measured on known_faces/: two DIFFERENT students are only 0.536 apart,
# so this must stay below that or the wrong student gets marked.
MATCH_THRESHOLD = 0.50

# Gap between best match vs next person
# Higher gap = more confident it's the right person
# 0.08 = minimum gap required (keeps wrong people out)
MIN_GAP = 0.05

# A weak match (distance above SURE_DISTANCE) must beat the next student by
# WEAK_GAP. Seen on the real webcam: 0.47 with two students almost level,
# which could mark the wrong person.
SURE_DISTANCE = 0.42
WEAK_GAP      = 0.10

# Same person in MIN_VOTES of the last VOTE_FRAMES checks → mark attendance.
# One check can be wrong; two that agree are safe and still fast.
VOTE_FRAMES = 3
MIN_VOTES   = 2

# The student must blink before attendance is marked, so holding up a photo
# does nothing. False = mark as soon as the face is recognised.
NEED_BLINK = True

# Cooldown — same person not re-marked within N seconds
COOLDOWN_SECS = 30

# Auto-absent: when a class ends, its students with no record get "Absent",
# even if nobody came. Not on leave days (teacher page → Attendance → Leave days).
AUTO_ABSENT = True

# A scan up to N minutes after class still counts as Present
# (it replaces the automatic Absent)
LATE_SCAN_MINS = 15

# Single scan mode gives up after this long
SINGLE_SCAN_SECS = 12

# If the server was off, classes missed in the last N days are completed on start
# (a day without any attendance at all counts as a holiday)
CATCH_UP_DAYS = 7

# Face photos kept per student
MAX_FACE_PHOTOS = 5

# Subjects cache refresh interval (seconds)
SUBJECTS_CACHE_SECS = 60

# ─────────────────────────────────────────────
#  FIREBASE INIT
# ─────────────────────────────────────────────
print("🔥 Connecting to Firebase...")
try:
    cred = credentials.Certificate(SERVICE_ACCOUNT)
    firebase_admin.initialize_app(cred, {
        "databaseURL": FIREBASE_URL,
        "httpTimeout": 10})   # default is 120s: a weak network would hang everything
    print("✅ Firebase connected!")
except Exception as e:
    print(f"❌ Firebase error: {e}")
    sys.exit(1)

# ─────────────────────────────────────────────
#  LOAD KNOWN FACES
#  Photos are added from the teacher dashboard (📷 Face button).
#  The server saves and names them here by itself:
#  STU001_Name_1.jpg, _2.jpg, _3.jpg ...
# ─────────────────────────────────────────────
known_encodings = []
known_names     = []
known_ids       = []

print(f"\n📸 Loading faces from: {KNOWN_FACES_DIR}")
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

files = sorted([f for f in os.listdir(KNOWN_FACES_DIR)
                if f.lower().endswith(('.jpg','.jpeg','.png'))])

# Group photos by student_id
student_map = {}
for filename in files:
    base  = re.sub(r'(\.(jpg|jpeg|png))+$', '', filename, flags=re.IGNORECASE)
    parts = base.split("_", 1)
    if len(parts) < 2: continue
    sid   = parts[0]
    rest  = re.sub(r'_[0-9]+$', '', parts[1])   # remove trailing _1 _2 etc
    name  = rest.replace("_", " ").strip()
    if sid not in student_map:
        student_map[sid] = {'name': name, 'photos': []}
    student_map[sid]['photos'].append(os.path.join(KNOWN_FACES_DIR, filename))

# Encodings are remembered per photo file, so only new photos cost time at start
FACE_CACHE = os.path.join(BASE_DIR, "face_cache.json")
try:
    with open(FACE_CACHE, encoding="utf-8") as f: _old_cache = json.load(f)
except (OSError, ValueError):
    _old_cache = {}
_new_cache = {}

def shrink(img, limit=1000):
    big = max(img.shape[:2])
    if big <= limit: return img
    return cv2.resize(img, None, fx=limit/big, fy=limit/big, interpolation=cv2.INTER_AREA)

def photo_encoding(path):
    info = os.stat(path)
    key  = f"{os.path.basename(path)}|{info.st_size}|{int(info.st_mtime)}"
    if key not in _old_cache:
        img  = shrink(face_recognition.load_image_file(path))
        encs = face_recognition.face_encodings(img, num_jitters=2)
        # num_jitters=2: encodes face 2x with slight variations → more robust encoding
        _old_cache[key] = encs[0].tolist() if encs else None
    _new_cache[key] = _old_cache[key]
    return None if _old_cache[key] is None else np.array(_old_cache[key])

total_loaded = 0
for sid, info in student_map.items():
    name = info['name']
    ok   = 0
    for path in info['photos']:
        try:
            enc = photo_encoding(path)
            if enc is not None:
                known_encodings.append(enc)
                known_names.append(name)
                known_ids.append(sid)
                ok += 1; total_loaded += 1
            else:
                print(f"  ⚠️  No face: {os.path.basename(path)} — retake in good light")
        except Exception as e:
            print(f"  ❌ {os.path.basename(path)}: {e}")
    if ok:
        print(f"  ✅ {name} ({sid}) — {ok} photo(s)")

try:
    with open(FACE_CACHE, "w", encoding="utf-8") as f: json.dump(_new_cache, f)
except OSError as e:
    print(f"⚠️  Face cache not saved: {e}")

if not known_encodings:
    print("⚠️  No faces yet. Add photos in the teacher dashboard (📷 Face button).")

print(f"\n✅ {total_loaded} photos, {len(student_map)} students")
print(f"🎯 Threshold={MATCH_THRESHOLD} | Gap={MIN_GAP} | Votes={MIN_VOTES} of {VOTE_FRAMES}\n")

# ─────────────────────────────────────────────
#  FRAME QUALITY CHECK
#  Why: Blurry frames cause wrong encodings
#  Fix: Skip blurry frames
# ─────────────────────────────────────────────
def is_sharp(frame, threshold=60):
    """
    Laplacian variance = measure of sharpness.
    < 60  = blurry → skip this frame
    >= 60 = sharp enough → process
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() >= threshold

# ─────────────────────────────────────────────
#  SUBJECT CACHE — fetch once per minute
# ─────────────────────────────────────────────
_subjects_cache      = {}    # {teacherId: {sem: [subjects]}}
_active_sems_cache   = {}    # {teacherId: sem}
_subjects_cache_time = 0
_student_teacher     = {}    # {studentId: teacherId}

def as_dict(data):
    """Firebase returns a list when every key looks like a number."""
    if isinstance(data, dict): return data
    if isinstance(data, list):
        return {str(i): v for i, v in enumerate(data) if v is not None}
    return {}

def subject_list(data):
    return [x for x in as_dict(data).values() if isinstance(x, dict)]

def active_subjects(tid):
    """Subjects of the semester this teacher has set as active."""
    sems = _subjects_cache.get(tid)
    if isinstance(sems, list): return subject_list(sems)   # old flat format
    sems = as_dict(sems)
    if not sems: return []
    return subject_list(sems.get(_active_sems_cache.get(tid) or next(iter(sems))))

def get_subjects(student_id=None):
    """Active-semester subjects of the student's own teacher (all teachers if unknown)."""
    global _subjects_cache, _active_sems_cache, _subjects_cache_time
    now = time.time()
    if not _subjects_cache or (now - _subjects_cache_time) >= SUBJECTS_CACHE_SECS:
        try:
            _subjects_cache      = as_dict(db.reference("appdata/subjects").get())
            _active_sems_cache   = as_dict(db.reference("appdata/activeSems").get())
            _subjects_cache_time = now
            _student_teacher.clear()
            print(f"  📚 Subjects refreshed: {len(_subjects_cache)} teacher(s)")
        except Exception as e:
            print(f"  ⚠️  Subjects error: {e}")

    if student_id:
        try:
            if student_id in _students_cache:   # already downloaded, saves a request
                _student_teacher[student_id] = _students_cache[student_id][1]
            if student_id not in _student_teacher:
                _student_teacher[student_id] = db.reference(
                    f"appdata/students/{student_id}/registeredBy").get()
            own = active_subjects(_student_teacher[student_id])
            if own: return own
        except Exception as e:
            print(f"  ⚠️  Student lookup error: {e}")

    return [sub for tid in _subjects_cache for sub in active_subjects(tid)]

# ─────────────────────────────────────────────
#  ATTENDANCE RECORDS
#  Always changed inside a Firebase transaction, so a network
#  error or a teacher saving at the same moment loses nothing.
# ─────────────────────────────────────────────
def clean_records(data):
    if isinstance(data, dict): data = list(data.values())
    return [r for r in (data or []) if isinstance(r, dict)]

def record_key(rec):
    """One record per student + subject + day. 5/1/2026 and 05/01/2026 are the same day."""
    m   = re.match(r'\s*(\d{1,2})/(\d{1,2})/(\d{4})', str(rec.get("timestamp") or ""))
    day = tuple(int(x) for x in m.groups()) if m else None
    return (rec.get("studentId"), rec.get("subjectId") or rec.get("subjectName") or "", day)

def add_attendance(new_rec):
    """Returns (already_marked, all_records). Raises if Firebase can't be reached."""
    key     = record_key(new_rec)
    outcome = {}

    def txn(current):
        # A late scan replaces an automatic Absent, never a teacher's own mark
        records = [r for r in clean_records(current)
                   if not (record_key(r) == key and r.get("source") == "auto-absent")]
        outcome["already"] = any(record_key(r) == key for r in records)
        return records if outcome["already"] else [new_rec] + records

    saved = db.reference("appdata/attendance").transaction(txn)
    return outcome["already"], clean_records(saved)

# ─────────────────────────────────────────────
#  TIME HELPERS
# ─────────────────────────────────────────────
def time_to_mins(t_str):
    if not t_str: return -1
    clean = str(t_str).strip().upper()
    m = re.search(r'(\d{1,2}):(\d{2})(?::\d{2})?\s*(AM|PM)?', clean)
    if not m: return -1
    h, mn = int(m.group(1)), int(m.group(2))
    ampm  = m.group(3)
    if ampm == 'PM' and h != 12: h += 12
    if ampm == 'AM' and h == 12: h = 0
    return h * 60 + mn

def sub_time_range(sub_time):
    if not sub_time: return None
    cleaned = sub_time.strip().replace('\u2013','-').replace('\u2014','-')
    parts   = re.split(r'\s*-\s*', cleaned, maxsplit=1)
    if len(parts) < 2: return None
    raw_start, raw_end = parts[0].strip(), parts[1].strip()
    full_upper = cleaned.upper()
    has_pm = 'PM' in full_upper
    has_am = 'AM' in full_upper
    if 'AM' not in raw_start.upper() and 'PM' not in raw_start.upper():
        if has_pm:   raw_start += ' PM'
        elif has_am: raw_start += ' AM'
    s = time_to_mins(raw_start)
    e = time_to_mins(raw_end)
    if s < 0 or e < 0: return None
    if s > e and s > 720: s -= 12 * 60
    return (s, e)

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

def held_on(sub, weekday):
    """Is this class on that weekday (0 = Monday)? No day written = every day."""
    days = [i for i, d in enumerate(WEEKDAYS)
            if re.search(r"\b" + d, str(sub.get("days") or ""), re.IGNORECASE)]
    return not days or weekday in days

def is_break(sub):
    """Break and lunch are in the timetable, but nobody is absent from them."""
    return bool(re.search(r"\b(break|lunch|interval|recess)\b", str(sub.get("name") or ""), re.IGNORECASE))

def timetable_from(sub):
    """When this subject was added or its time/days last changed (seconds)."""
    added = re.fullmatch(r"sub_(\d{13})", str(sub.get("id") or ""))
    return max(sub.get("from") or 0, int(added.group(1)) if added else 0) / 1000

def find_subject_for_time(scan_time_str, all_subjects):
    scan_mins = time_to_mins(scan_time_str)
    if scan_mins < 0: return None
    candidates = []
    for sub in all_subjects:
        rng = sub_time_range(sub.get('time',''))
        if not rng or not held_on(sub, time.localtime().tm_wday): continue
        start, end = rng
        if (start - 30) <= scan_mins <= (end + LATE_SCAN_MINS):
            # end is exclusive: 9:20 belongs to the 9:20 class, not the one that just ended
            priority = 0 if start <= scan_mins < end else 1
            diff     = 0 if priority == 0 else abs(scan_mins - start)
            candidates.append((priority, diff, sub))
    if not candidates: return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]

FALLBACK_SUBJECTS = [
    {"id":"sub_001","name":"Discrete Mathematics",                  "code":"24MAT205","time":"8:30 – 9:20 AM"},
    {"id":"sub_002","name":"Digital Electronics & Microprocessors", "code":"24ECE305","time":"9:20 – 10:10 AM"},
    {"id":"sub_003","name":"Design Thinking",                       "code":"24CSE303","time":"10:10 – 11:00 AM"},
    {"id":"sub_004","name":"Design and Analysis of Algorithms",     "code":"24CSE407","time":"11:15 – 12:05 PM"},
    {"id":"sub_005","name":"Operating Systems",                     "code":"24CSE408","time":"12:05 – 12:55 PM"},
    {"id":"sub_006","name":"Introduction to Computational Biology", "code":"24OEC912","time":"1:25 – 2:15 PM"},
    {"id":"sub_007","name":"Environmental Science",                 "code":"24MAC003","time":"2:15 – 3:05 PM"},
]

def get_period_label():
    t    = time.localtime()
    mins = t.tm_hour * 60 + t.tm_min
    schedule = [
        (8*60+30,  9*60+20,  "Period 1 (8:30-9:20)"),
        (9*60+20,  10*60+10, "Period 2 (9:20-10:10)"),
        (10*60+10, 11*60+0,  "Period 3 (10:10-11:00)"),
        (11*60+15, 12*60+5,  "Period 4 (11:15-12:05)"),
        (12*60+5,  12*60+55, "Period 5 (12:05-12:55)"),
        (13*60+25, 14*60+15, "Period 6 (1:25-2:15)"),
        (14*60+15, 15*60+5,  "Period 7 (2:15-3:05)"),
        (15*60+20, 16*60+10, "Period 8 (3:20-4:10)"),
    ]
    for start, end, name in schedule:
        if start <= mins < end:
            return name
    return "Free Period"

# ─────────────────────────────────────────────
#  SAVE ATTENDANCE (async — camera never waits)
# ─────────────────────────────────────────────
def save_attendance_async(name, student_id):
    t = threading.Thread(
        target=_save_attendance_worker,
        args=(name, student_id),
        daemon=True
    )
    t.start()

def _save_attendance_worker(name, student_id):
    try:
        name = re.sub(r'\.(jpg|jpeg|png)$', '', name, flags=re.IGNORECASE).strip()

        timestamp = time.strftime("%d/%m/%Y, %I:%M:%S %p")
        time_str  = time.strftime("%I:%M %p")
        today     = time.strftime("%d/%m/%Y")
        period    = get_period_label()

        print(f"\n  👤 {name} ({student_id}) | {time_str} | {period}")

        all_subjects = get_subjects(student_id) or FALLBACK_SUBJECTS
        matched_sub  = find_subject_for_time(time_str, all_subjects)
        if not matched_sub:   # maybe the teacher added it a moment ago
            global _subjects_cache_time
            _subjects_cache_time = 0
            matched_sub = find_subject_for_time(time_str, get_subjects(student_id) or FALLBACK_SUBJECTS)

        if matched_sub:
            sub_id   = matched_sub.get("id",   "")
            sub_name = matched_sub.get("name", period)
            sub_code = matched_sub.get("code", "")
            sub_time = matched_sub.get("time", time_str)
            print(f"  ✅ Subject: {sub_name} ({sub_code})")
        else:
            sub_id   = ""
            sub_name = period
            sub_code = ""
            sub_time = time_str
            print(f"  ⚠️  No subject match — using: {sub_name}")

        already_marked, records = add_attendance({
            "timestamp":   timestamp,
            "studentId":   student_id,
            "name":        name,
            "status":      "Present",
            "markedBy":    "Face-Recognition",
            "subjectId":   sub_id,
            "subjectName": sub_name,
            "subjectCode": sub_code,
            "subjectTime": sub_time,
            "source":      "face-recognition"
        })
        if already_marked:
            print(f"  ℹ️  Already marked: {name} — {sub_name}")
        else:
            print(f"  ✅ Marked Present: {name} — {sub_name}")

        # Calculate %
        by_day   = {}
        for r in records:
            if (r.get("studentId") == student_id and
                    (r.get("subjectId") or r.get("subjectName") or "") == (sub_id or sub_name)):
                by_day.setdefault(record_key(r), r)
        sub_recs = list(by_day.values())
        pres     = sum(1 for r in sub_recs if r.get("status")=="Present")
        total    = len(sub_recs)
        pct      = round(pres/total*100) if total else 0

        # Result node for OLED display
        db.reference("result").set({
            "name":          name,
            "status":        "Present",
            "id":            student_id,
            "period":        sub_name,
            "subjectName":   sub_name,
            "subjectCode":   sub_code,
            "pct":           str(pct),
            "alreadyMarked": already_marked,
            "ts":            int(time.time())
        })
        print(f"  📺 OLED: {name} | {sub_name} ({pct}%)")

        # ESP32 node
        db.reference(f"attendance/{student_id}").set({
            "name":        name,
            "status":      "Present",
            "period":      period,
            "subjectName": sub_name,
            "subjectCode": sub_code,
            "subjectTime": sub_time,
            "timestamp":   timestamp,
            "time":        time_str,
            "source":      "Face-Recognition"
        })

    except Exception as e:
        print(f"  ❌ Save error: {e} — NOT marked, will retry on next scan")
        last_seen.pop(student_id, None)   # no cooldown after a failed save
        try:
            db.reference("result").set({
                "name":name,"status":"Error",
                "subjectName":"Not saved, retry",
                "pct":"","alreadyMarked":False,
                "ts":int(time.time())
            })
        except: pass

_last_unknown = 0

# ─────────────────────────────────────────────
#  AUTO ABSENT — runs in the background
# ─────────────────────────────────────────────
_students_cache      = {}    # {studentId: (name, teacherId, registered time)}
_students_cache_time = 0
_web_photos          = {}    # {studentId: profile photo} waiting to be learned
_tried_photos        = {}    # {studentId: hash} so a bad photo isn't retried forever
_absent_done         = set() # {(day, teacherId, subjectId)} finished
_absent_since        = None

def get_students():
    """Cached 10 min: this download includes every student's photo."""
    global _students_cache, _students_cache_time
    if not _students_cache or time.time() - _students_cache_time > 600:
        data  = as_dict(db.reference("appdata/students").get())
        cache = {}
        for sid, v in data.items():
            if not isinstance(v, dict): continue
            cache[sid] = (v.get("name") or sid, v.get("registeredBy"),
                          (v.get("registeredTs") or 0) / 1000)
            photo = v.get("photo")
            if photo and sid not in known_ids and _tried_photos.get(sid) != hash(photo):
                _web_photos[sid] = photo
        _students_cache      = cache
        _students_cache_time = time.time()
    return _students_cache

def load_web_faces():
    """No photo in known_faces/? Learn the face from the website profile photo.
    Runs only on the main thread: the face models can't be shared between threads."""
    while _web_photos:
        sid, photo = _web_photos.popitem()
        _tried_photos[sid] = hash(photo)
        name = _students_cache.get(sid, (sid,))[0]
        try:
            raw  = np.frombuffer(base64.b64decode(photo.split(",", 1)[-1]), np.uint8)
            img  = cv2.cvtColor(cv2.imdecode(raw, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            encs = face_recognition.face_encodings(img, num_jitters=2)
        except Exception as e:
            print(f"  ❌ Website photo of {name}: {e}")
            continue
        if encs:
            known_names.append(name)
            known_ids.append(sid)
            known_encodings.append(encs[0])
            print(f"  ✅ {name} ({sid}) — website photo")
            set_face_status(sid)
        else:
            print(f"  ⚠️  No clear face in website photo: {name} ({sid})")

# ─────────────────────────────────────────────
#  FACE PHOTOS FROM THE TEACHER DASHBOARD
#  Website puts photos in appdata/faceUploads, the server checks them,
#  saves the good ones in known_faces/ and removes them from Firebase.
#  Main thread only (see load_web_faces).
# ─────────────────────────────────────────────
_last_upload_check = 0

def set_face_status(sid, error=""):
    """What the teacher sees next to the student."""
    db.reference(f"appdata/faceStatus/{sid}").set({
        "count": known_ids.count(sid), "error": error, "ts": int(time.time())})

def publish_face_status():
    current = as_dict(db.reference("appdata/faceStatus").get())
    for sid in get_students():
        old = current.get(sid)
        if not isinstance(old, dict) or old.get("count") != known_ids.count(sid):
            set_face_status(sid)

def face_files(sid):
    return [f for f in os.listdir(KNOWN_FACES_DIR)
            if f.split("_", 1)[0] == sid and f.lower().endswith(('.jpg','.jpeg','.png'))]

def clear_faces(sid):
    """Forget a student's face. Files are moved to removed_faces/, not deleted."""
    removed = os.path.join(os.path.dirname(KNOWN_FACES_DIR), "removed_faces")
    for f in face_files(sid):
        os.makedirs(removed, exist_ok=True)
        os.replace(os.path.join(KNOWN_FACES_DIR, f),
                   os.path.join(removed, f"{int(time.time())}_{f}"))
    keep = [i for i, x in enumerate(known_ids) if x != sid]
    encs, names, ids = ([lst[i] for i in keep] for lst in (known_encodings, known_names, known_ids))
    known_encodings[:], known_names[:], known_ids[:] = encs, names, ids

def learn_photo(sid, name, photo):
    """Returns an error for the teacher, or "" when the photo was accepted."""
    if known_ids.count(sid) >= MAX_FACE_PHOTOS:
        return f"Maximum {MAX_FACE_PHOTOS} photos"
    try:
        raw = np.frombuffer(base64.b64decode(str(photo).split(",", 1)[-1]), np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        bgr = shrink(bgr)
    except Exception:
        return "Photo can't be opened"
    rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb)
    if not locs: return "No clear face, retake in good light"
    area = lambda loc: (loc[2]-loc[0]) * (loc[1]-loc[3])
    locs.sort(key=area, reverse=True)
    if len(locs) > 1 and area(locs[1]) > area(locs[0]) / 4:
        return "More than one person in the photo"
    enc = face_recognition.face_encodings(rgb, locs[:1], num_jitters=2)[0]

    for other_id, other_name, other in zip(known_ids, known_names, known_encodings):
        if other_id != sid and np.linalg.norm(other - enc) < MATCH_THRESHOLD:
            return f"This face is already {other_name} ({other_id})"

    safe = re.sub(r'[^A-Za-z0-9 ]+', ' ', name).strip() or "Student"
    n    = 1
    while os.path.exists(os.path.join(KNOWN_FACES_DIR, f"{sid}_{safe}_{n}.jpg")): n += 1
    with open(os.path.join(KNOWN_FACES_DIR, f"{sid}_{safe}_{n}.jpg"), "wb") as f:
        f.write(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    known_names.append(name)
    known_ids.append(sid)
    known_encodings.append(enc)
    return ""

def process_face_uploads():
    global _last_upload_check, _students_cache_time
    if time.time() - _last_upload_check < 3: return
    _last_upload_check = time.time()
    for sid, items in as_dict(db.reference("appdata/faceUploads").get()).items():
        node = db.reference(f"appdata/faceUploads/{sid}")
        # sid becomes a file name, and "_" separates ID from name there
        if not re.fullmatch(r'[A-Za-z0-9-]+', sid):
            node.delete()
            set_face_status(sid, "Student ID can only have letters, numbers and -")
            continue
        name  = db.reference(f"appdata/students/{sid}/name").get()
        error = ""
        for key, item in sorted(as_dict(items).items()):
            if not isinstance(item, dict): item = {}
            if item.get("action") == "clear":
                clear_faces(sid)
                _tried_photos.pop(sid, None)
                print(f"  🗑  Face photos removed: {name or sid}")
            elif name:
                problem = learn_photo(sid, str(name), item.get("photo"))
                error   = problem or error
                print(f"  {'❌' if problem else '✅'} Face photo {name} ({sid}) {problem}")
            node.child(key).delete()
        _students_cache_time = 0   # pick up new / deleted students
        if name: set_face_status(sid, error)

def warn_students_without_face():
    names = [f"{v[0]} ({sid})" for sid, v in get_students().items() if sid not in known_ids]
    if names:
        print(f"  ⚠️  No face photo, so they become Absent unless marked by hand: {', '.join(names)}")

def get_absent_since():
    """When auto-absent was first switched on. Classes before that are left alone."""
    global _absent_since
    if _absent_since is None:
        ref   = db.reference("appdata/autoAbsentSince")
        since = ref.get()
        if not since:
            since = int(time.time())
            ref.set(since)
        _absent_since = since
    return _absent_since

def ended_classes():
    """[(key, teacherId, subject, class start, class end)] not finished yet."""
    since, now, due = get_absent_since(), time.time(), []
    today = time.localtime()
    for back in range(CATCH_UP_DAYS, -1, -1):
        midnight = time.mktime((today.tm_year, today.tm_mon, today.tm_mday - back, 0, 0, 0, 0, 0, -1))
        day      = time.strftime("%d/%m/%Y", time.localtime(midnight))
        for tid in list(_subjects_cache):
            for sub in active_subjects(tid):
                rng = sub_time_range(sub.get("time", ""))
                key = (day, tid, sub.get("id"))
                if not rng or key in _absent_done or is_break(sub): continue
                if not held_on(sub, time.localtime(midnight).tm_wday): continue
                start, end = midnight + rng[0]*60, midnight + rng[1]*60
                if max(since, timetable_from(sub)) < end <= now: due.append((key, tid, sub, start, end))
    return due

def without_leave(due):
    """Drops the classes on days their teacher marked as leave."""
    leaves = as_dict(db.reference("appdata/leaves").get())
    # "31/12/2026" → "2026-12-31", as the website stores it
    return [d for d in due if "-".join(reversed(d[0][0].split("/"))) not in as_dict(leaves.get(d[1]))]

def find_absentees(due, records):
    """Absent records for students who have no record in those classes."""
    have  = {record_key(r) for r in records}
    came  = {(r.get("studentId"), record_key(r)[2]) for r in records}
    today = time.strftime("%d/%m/%Y")
    out   = []
    for (day, _, _), tid, sub, _, end in due:
        # The day a student is added counts as a full day
        own = [(sid, name) for sid, (name, t, registered) in get_students().items()
               if t == tid and time.localtime(registered)[:3] <= time.localtime(end)[:3]]
        date = tuple(int(x) for x in day.split("/"))
        # An earlier day without any record = holiday, or the server was never on
        if day != today and not any((sid, date) in came for sid, _ in own): continue
        stamp = time.strftime("%d/%m/%Y, %I:%M:%S %p", time.localtime(end))
        rows  = [{
            "timestamp":   stamp,
            "studentId":   sid,
            "name":        name,
            "status":      "Absent",
            "markedBy":    "Auto-Absent",
            "subjectId":   sub.get("id", ""),
            "subjectName": sub.get("name", ""),
            "subjectCode": sub.get("code", ""),
            "subjectTime": sub.get("time", ""),
            "source":      "auto-absent"
        } for sid, name in own]
        out += [r for r in rows if record_key(r) not in have]
    return out

def check_ended_classes():
    get_subjects()   # refreshes the cache
    due = ended_classes()
    if due: due = without_leave(due)   # read each time: leave can be set or cancelled any moment
    if not due: return
    ref = db.reference("appdata/attendance")
    if find_absentees(due, clean_records(ref.get())):
        added = []
        def txn(current):
            records  = clean_records(current)
            added[:] = find_absentees(due, records)
            return added + records
        ref.transaction(txn)
        for r in added:
            print(f"  🚫 Absent: {r['name']} — {r['subjectName']} ({r['timestamp'][:10]})")
    # Keep checking until late scans are closed, then that class is finished
    now = time.time()
    _absent_done.update(key for key, _, _, _, end in due if now > end + LATE_SCAN_MINS*60)

def auto_absent_loop():
    while True:
        try:
            check_ended_classes()
        except Exception as e:
            print(f"  ⚠️  Auto-absent error: {e} — will retry")
        time.sleep(30)

def save_unknown_async():
    global _last_unknown
    if time.time() - _last_unknown < 5: return   # not on every frame
    _last_unknown = time.time()
    def _w():
        try:
            db.reference("result").set({
                "name":"Unknown","status":"Unknown",
                "alreadyMarked":False,"pct":"",
                "subjectName":"","subjectCode":"",
                "ts":int(time.time())
            })
        except: pass
    threading.Thread(target=_w, daemon=True).start()

# ─────────────────────────────────────────────
#  FACE MATCH — single frame
#  Returns (student_id, distance) or None
# ─────────────────────────────────────────────
_last_unsure = 0

def match_face(enc):
    """
    3-layer match:
      Layer 1 — distance threshold
      Layer 2 — multi-photo best (student may have beard/motta photos)
      Layer 3 — confidence gap (must be clearly better than next person)
    """
    distances = face_recognition.face_distance(known_encodings, enc)
    if len(distances) == 0:
        return None

    best_idx      = int(np.argmin(distances))
    candidate_id  = known_ids[best_idx]

    # Layer 2: pick best photo for this student
    all_idx   = [j for j,sid in enumerate(known_ids) if sid==candidate_id]
    all_dists = [float(distances[j]) for j in all_idx]
    best_dist = min(all_dists)

    # Quick reject — too far even before gap check
    if best_dist >= MATCH_THRESHOLD:
        return None

    # Layer 3: gap check — is this student CLEARLY better than others?
    other_dists = [float(distances[j]) for j,sid in enumerate(known_ids)
                   if sid != candidate_id]
    second_best = min(other_dists) if other_dists else 1.0
    gap         = second_best - best_dist

    if gap < (MIN_GAP if best_dist < SURE_DISTANCE else WEAK_GAP):
        # Too ambiguous — two students look similar at this angle
        global _last_unsure
        if time.time() - _last_unsure > 3:
            _last_unsure = time.time()
            print(f"  ⚡ Not sure who this is (dist={best_dist:.2f} gap={gap:.2f}) — "
                  "come closer, or add more face photos in the dashboard")
        return None

    return (candidate_id, best_dist)

# ─────────────────────────────────────────────
#  CONTINUOUS CAMERA — MAIN LOOP
# ─────────────────────────────────────────────
last_seen = {}   # {student_id: timestamp} cooldown tracker

def open_camera():
    # Windows' own driver (MSMF) measured faster than DirectShow here:
    # 1.2s to open and 30 fps, against 2.2s and 15 fps.
    return cv2.VideoCapture(0)

# ─────────────────────────────────────────────
#  TRIGGER WATCH — one Firebase request takes ~0.4s, so it runs
#  in the background and the camera never waits for the internet
# ─────────────────────────────────────────────
_trigger = {"data": None}

def trigger_watch_loop():
    ref, fails = db.reference("trigger"), 0
    while True:
        try:
            _trigger["data"] = ref.get()
            if fails >= 3: print("🌐 Internet is back")
            fails = 0
        except Exception as e:
            fails += 1
            if fails == 3: print(f"🌐 No internet, retrying... ({type(e).__name__})")
        time.sleep(0.2 if not fails else 1)

def start_trigger_watch():
    threading.Thread(target=trigger_watch_loop, daemon=True).start()

def trigger_is_on():
    data = _trigger["data"]
    return isinstance(data, dict) and bool(data.get("scan"))

def trigger_off():
    try:
        db.reference("trigger").set({"scan":False,"continuous":False,"ts":int(time.time())})
    except Exception as e:
        print(f"⚠️  Firebase error: {e}")

engine = FaceEngine()   # face calculations run in their own process

class FaceWorker:
    """Checks the newest frame in the background so the video stays smooth."""
    def __init__(self):
        self.cond, self.frame, self.result, self.running = threading.Condition(), None, None, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, frame):
        with self.cond:
            self.frame = frame
            self.cond.notify()

    def take(self):
        """Faces of the last check, or None if there is no new result."""
        with self.cond:
            result, self.result = self.result, None
            return result

    def stop(self):
        with self.cond:
            self.running = False
            self.cond.notify()
        self.thread.join(5)

    def _run(self):
        while True:
            with self.cond:
                while self.running and self.frame is None: self.cond.wait()
                if not self.running: return
                frame, self.frame = self.frame, None
            try:
                faces = engine.find_faces(frame)
            except Exception as e:
                print(f"⚠️  Face check error: {e}")
                faces = []
            with self.cond: self.result = faces

def camera_failed(message):
    print(f"❌ {message}")
    now = int(time.time())
    try:
        db.reference("result").set({
            "name":"ERROR","status":"Error","subjectName":message,"ts":now})
    except Exception as e:
        print(f"⚠️  Firebase error: {e}")
    trigger_off()

def check_faces(faces, history, live):
    """Votes on one round of faces and marks attendance. Returns [(box, color, label)]."""
    now, seen, labels = time.time(), set(), []
    matches = [match_face(enc) for _, enc in faces]
    history.append({m[0] for m in matches if m})
    del history[:-VOTE_FRAMES]

    for (box, enc), match in zip(faces, matches):
        track = live.find(box, now)
        if not match:
            distances = face_recognition.face_distance(known_encodings, enc)
            nearest   = float(np.min(distances)) if len(distances) else 1
            if nearest < MATCH_THRESHOLD: labels.append((box, (0,165,255), "Not sure - come closer"))
            else:
                labels.append((box, (0,0,255), "Unknown"))
                track.sid = None   # a blink of a stranger must not count for a photo shown next
            # Only fire unknown if clearly not anyone
            if len(distances) and nearest > 0.65:
                save_unknown_async()
            continue

        sid, dist = match
        name  = known_names[known_ids.index(sid)]
        conf  = round((1 - dist) * 100)
        votes = sum(sid in ids for ids in history)
        alive = live.is_live(track, sid, now) or not NEED_BLINK
        since = now - last_seen.get(sid, 0)
        if since < COOLDOWN_SECS:
            labels.append((box, (0,255,0) if since < 3 else (0,200,255), f"{name} OK"))
        elif votes < MIN_VOTES:
            labels.append((box, (255,140,0), f"{name} ({conf}%) [{votes}/{MIN_VOTES}]"))
        elif not alive:
            labels.append((box, (0,200,255), f"{name} - blink your eyes"))
            if now - track.since > 8 and not track.told:
                track.told = True
                print(f"  👁  {name}: no blink seen, so not marked (a photo?). Eye change {track.peak:.2f}")
        elif sid not in seen:
            seen.add(sid)
            last_seen[sid] = now
            print(f"\n🎯 CONFIRMED: {name} ({sid})")
            print(f"   dist={dist:.3f} conf={conf}%" + (f" | blinked (eye change {track.peak:.2f})" if NEED_BLINK else ""))
            labels.append((box, (0,255,0), f"{name} OK"))
            save_attendance_async(name, sid)   # camera not blocked
    return labels

def run_continuous_camera(single=False):
    """single: one scan only. Ends after a student is marked, or after SINGLE_SCAN_SECS."""
    last_seen.clear()
    opened = time.time()
    print("\n📷 Opening webcam...")
    cap = open_camera()
    if not cap.isOpened():
        camera_failed("Webcam not found")
        return

    # Camera settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # minimal buffer = less lag

    worker       = FaceWorker()
    history      = []     # students matched in the last checks
    live         = LiveFaces()   # watches for blinks
    labels       = []
    labels_time  = 0
    checks       = 0
    failed_reads = 0      # consecutive frames the webcam failed to give
    dark_since   = None
    dark_told    = False
    shown        = False

    try:
        while True:
            if single:
                if last_seen or time.time() - opened > SINGLE_SCAN_SECS: break
            elif not trigger_is_on():
                print("🛑 Trigger OFF — closing camera")
                break

            ret, frame = cap.read()
            if not ret:
                failed_reads += 1
                if failed_reads > 150:   # ~3s: unplugged, or another app took the webcam
                    camera_failed("Webcam stopped")
                    break
                time.sleep(0.02)
                continue
            failed_reads = 0

            now, hint = time.time(), ""
            if NEED_BLINK: live.step(frame, now)   # every frame: a blink lasts only 0.2s
            if frame.mean() < 25:        # a covered lens gives an almost black picture
                hint       = "Camera is dark - open the cover / switch on light"
                dark_since = dark_since or now
                if now - dark_since > 3 and not dark_told:
                    dark_told = True
                    print("⚠️  Camera picture is black: open the camera cover or switch on the light")
                    threading.Thread(target=show_camera_dark, daemon=True).start()
            else:
                dark_since, dark_told = None, False
                if is_sharp(frame, threshold=15): worker.submit(frame.copy())
                else: hint = "Blurry frame - hold still"

            faces = worker.take()
            if faces is not None:
                checks     += 1
                labels      = check_faces(faces, history, live)
                labels_time = now
            elif now - labels_time > 1.5:
                labels = []

            for (top, right, bottom, left), color, text in labels:
                cv2.rectangle(frame, (left,top), (right,bottom), color, 2)
                cv2.putText(frame, text, (left, max(top-8, 40)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            if hint:
                cv2.putText(frame, hint, (10,460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 1)
            cv2.rectangle(frame, (0,0), (640,28), (0,0,0), -1)
            cv2.putText(frame, f"BlinkAttend | Q = stop | checks={checks}",
                (6,18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,255,100), 1)

            cv2.imshow("BlinkAttend", frame)
            key = cv2.waitKey(1) & 0xFF
            if not shown:
                shown = True
                cv2.setWindowProperty("BlinkAttend", cv2.WND_PROP_TOPMOST, 1)   # not hidden behind Chrome
                print(f"✅ Camera ready in {time.time()-opened:.1f}s! Press Q to stop")
                print("─" * 44)
            elif key in [ord('q'), 27] or cv2.getWindowProperty("BlinkAttend", cv2.WND_PROP_VISIBLE) < 1:
                trigger_off()
                break
    finally:
        worker.stop()
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    print("📷 Camera closed!")

def show_camera_dark():
    try:
        db.reference("result").set({
            "name":"ERROR","status":"Error","subjectName":"Camera is dark","ts":int(time.time())})
    except Exception: pass

# ─────────────────────────────────────────────
#  MAIN — TRIGGER WATCHER
# ─────────────────────────────────────────────
def watch_trigger():
    print("\n" + "━"*46)
    print("  BlinkAttend Face Server")
    print(f"  🎯 Threshold : {MATCH_THRESHOLD}")
    print(f"  🗳️  Votes     : {MIN_VOTES} of {VOTE_FRAMES} checks must agree")
    print(f"  💡 Preprocessing: CLAHE lighting fix ON")
    print(f"  🔍 Blur filter: ON (skip bad frames)")
    print(f"  ⚡ Async Firebase writes: ON")
    print(f"  👁  Blink check: {'ON (photos are not marked)' if NEED_BLINK else 'OFF'}")
    print(f"  ⏱️  Cooldown: {COOLDOWN_SECS}s per student")
    print("━"*46)
    print("\nTip: Student not recognised → add 2-3 more photos in the teacher dashboard")
    print("Tip: Wrong matches → lower MATCH_THRESHOLD to 0.45\n")

    trigger_ref = db.reference("trigger")
    last_ts     = 0

    # Pre-load subject cache
    print("📚 Pre-loading subjects from Firebase...")
    get_subjects()

    try:
        old = trigger_ref.get()
        if isinstance(old, dict): last_ts = old.get("ts", 0)
    except Exception as e:
        print(f"⚠️  Error: {e}")
    try:
        get_students()
        load_web_faces()
        process_face_uploads()
        publish_face_status()
        warn_students_without_face()
    except Exception as e:
        print(f"⚠️  Students error: {e}")
    if AUTO_ABSENT:
        threading.Thread(target=auto_absent_loop, daemon=True).start()
        print(f"🚫 Auto-absent: ON (missed classes are completed for {CATCH_UP_DAYS} days)")
    start_trigger_watch()
    engine.start()   # loaded now, so the first scan is fast too
    print("⏳ Waiting for the ESP32 button...")

    while True:
        try:
            data = _trigger["data"]
            if data and isinstance(data, dict):
                ts         = data.get("ts", 0)
                scan       = data.get("scan", False)
                continuous = data.get("continuous", False)

                if scan and ts != last_ts:
                    last_ts = ts
                    print(f"\n🔔 Trigger received! continuous={continuous}")

                    if continuous:
                        print("▶️  CONTINUOUS MODE")
                        run_continuous_camera()
                        print("⏹  Ended. Waiting for next trigger...")
                    else:
                        print("▶️  SINGLE SCAN MODE")
                        trigger_ref.update({"scan": False})
                        run_continuous_camera(single=True)   # marks attendance itself
                        if not last_seen: save_unknown_async()

            process_face_uploads()   # photos added in the teacher dashboard
            get_students()
            load_web_faces()
            time.sleep(0.1)

        except KeyboardInterrupt:
            print("\n👋 Server stopped!")
            break
        except Exception as e:
            print(f"⚠️  Error: {e}")
            time.sleep(2)

if __name__ == "__main__":
    watch_trigger()