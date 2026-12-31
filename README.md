# BlinkAttend

**Automatic classroom attendance with face recognition and a blink check.**

Press a button, look at the camera, blink. The attendance appears on the web
dashboard right away. Holding up a photo does not work, because a photo cannot blink.

### ▶ [Open the live demo](https://yugabharathi-dev.github.io/blinkattend/)

The demo shows the dashboard with sample data. The camera part runs on your own computer.

### 🎬 [Watch the full video (2 minutes, with sound)](https://yugabharathi-dev.github.io/blinkattend/docs/demo.mp4)

[![Demo video: from starting the server to the student's phone](docs/demo-cover.jpg)](https://yugabharathi-dev.github.io/blinkattend/docs/demo.mp4)

The 3D and camera scenes are animations. The teacher and student screens are the real app with sample data.

`ESP32` `Python` `OpenCV` `Firebase` `JavaScript`

![Teacher page with today's classes and the latest attendance](docs/teacher-today.png)

**Contents:** [What it does](#what-it-does) · [How it works](#how-it-works) ·
[Try the dashboard in one minute](#try-the-dashboard-in-one-minute) ·
[Full setup](#full-setup-step-by-step) · [Daily use](#daily-use) ·
[Problems and fixes](#problems-and-fixes) · [Limits](#limits)

---

## What it does

| Feature | Details |
|---|---|
| Face recognition | Recognises students from up to 5 photos each |
| Blink check | A student is marked only after a blink |
| Knows the class | Finds the current subject from the timetable, by day and time |
| Automatic Absent | When a class ends, everyone without attendance is marked Absent |
| Late students | A scan up to 15 minutes after class still counts |
| Leave days | Nobody is marked Absent on a leave day |
| Three dashboards | Student, teacher and admin |
| 75% tracking | Shows how many classes a student can miss or still needs |
| Corrections | Teachers can change any record and download the log for Excel |

---

## How it works

### The parts

```mermaid
flowchart LR
    A["ESP32<br/>push button + OLED"] -- "1. start" --> B[("Firebase<br/>Realtime Database")]
    B -- "2. start" --> C["Python face server<br/>laptop + webcam"]
    C -- "3. attendance" --> B
    B -- "4. name and percentage" --> A
    B -- "5. live update" --> D["Web dashboard<br/>student, teacher, admin"]
    D -- "students, photos, timetable" --> B
```

The parts never talk to each other directly. They all read and write the same
Firebase database, so each one can run in a different place.

### One scan, from button to dashboard

```mermaid
sequenceDiagram
    actor S as Student
    participant E as ESP32
    participant F as Firebase
    participant P as Face server
    participant W as Dashboard

    S->>E: presses the button
    E->>F: trigger, scan = true
    F->>P: scan = true
    P->>P: opens the webcam
    S->>P: looks at the camera
    P->>P: recognises the face
    P-->>S: "blink your eyes" on the video
    S->>P: blinks
    P->>F: saves "Present"
    F->>E: name, subject, percentage
    E-->>S: result on the OLED
    F->>W: new record, shown live
```

### How the server decides

```mermaid
flowchart TD
    A["Camera picture"] --> B{"Face found?"}
    B -- No --> A
    B -- Yes --> C{"Close match to<br/>one student?"}
    C -- No --> D["Unknown or Not sure<br/>nothing is saved"]
    C -- Yes --> E{"Same student in<br/>2 of the last 3 checks?"}
    E -- No --> A
    E -- Yes --> F{"Blink seen?"}
    F -- No --> G["Shows: blink your eyes"]
    G --> A
    F -- Yes --> H["Finds the class<br/>from the timetable"]
    H --> I["Present"]
```

**How the blink check works:** the face is turned upright and compared with how it
looked a moment ago. If a photo is moved or tilted, the whole face changes. In a
blink, only the eyes change, and they are back within a second.

### When a class ends

```mermaid
flowchart LR
    A["Class ends"] --> B{"Leave day?"}
    B -- Yes --> C["Nobody is marked"]
    B -- No --> D{"Has a record?"}
    D -- Yes --> E["Stays as it is"]
    D -- No --> F["Absent"]
    F -- "scan within 15 minutes" --> G["Present"]
```

---

## Try the dashboard in one minute

No Firebase, Python or ESP32 needed.

1. Open the [live demo](https://yugabharathi-dev.github.io/blinkattend/), or download this project
   (**Code → Download ZIP**) and open `index.html`.
2. Press **Student demo**, **Teacher demo** or **Admin demo**, or sign in yourself:

| Role | ID | Password |
|---|---|---|
| Teacher | `TCH001` | `teacher-demo` |
| Student | `STU001` | `student-demo` |
| Admin | `ADMIN` | `admin-demo` |

The page says **Offline** and keeps the sample data in your browser only. Sign in as the
teacher, open **Attendance** and use **Mark by hand** to see how it works.

| Attendance and leave days | Student page |
|---|---|
| ![Attendance log and leave days](docs/teacher-attendance.png) | ![Student page with the percentage for each subject](docs/student.png) |

---

## Full setup, step by step

```mermaid
flowchart LR
    A["1. Download"] --> B["2. Firebase"] --> C["3. Addresses"] --> D["4. Python"] --> E["5. ESP32"] --> F["6. Students"] --> G["7. First scan"]
```

**You need:** a computer with a webcam, Python 3.11, a Google account, and either a
free [Wokwi](https://wokwi.com) account or a real ESP32.

### Step 1: Download the project

```
git clone https://github.com/yugabharathi-dev/blinkattend.git
cd blinkattend
```

### Step 2: Create the Firebase database

1. Open the [Firebase console](https://console.firebase.google.com) and create a project.
2. Go to **Realtime Database → Create database** and choose **test mode**.
3. Copy the database address. It looks like `https://YOUR-PROJECT-default-rtdb.firebaseio.com`.
4. Go to **Project settings → Service accounts → Generate new private key**.
5. Rename the downloaded file to `serviceAccount.json` and put it in the
   `face_attendance` folder.

> **Never share or upload `serviceAccount.json`.** It gives full access to your
> database. The `.gitignore` in this project already keeps it out of Git.
>
> Test mode lets anyone with the address read and change the data. Use only sample
> data with it.

### Step 3: Put in your database address

Replace the `YOUR-PROJECT` address in these three files:

| File | Look for |
|---|---|
| `index.html` | `const FIREBASE_URL` |
| `face_attendance/face_server.py` | `FIREBASE_URL` |
| `esp32/blinkattend.ino` | `FIREBASE_BASE` |

### Step 4: Start the face server

```
pip install -r requirements.txt
cd face_attendance
python face_server.py
```

On Windows, `dlib` needs [CMake](https://cmake.org/download/) and the
[Visual Studio C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
to install. Keep this window open while the system is in use.

### Step 5: Set up the ESP32

Wiring, the same in Wokwi and on real hardware:

| Part | Pin | ESP32 |
|---|---|---|
| OLED SSD1306 (I2C) | SDA | GPIO 21 |
| | SCL | GPIO 22 |
| | VCC | 3V3 |
| | GND | GND |
| Push button | one side | GPIO 12 |
| | other side | GND |

```mermaid
flowchart LR
    subgraph ESP32
        P21["GPIO 21"]
        P22["GPIO 22"]
        P12["GPIO 12"]
        V["3V3"]
        G["GND"]
    end
    subgraph OLED
        SDA
        SCL
        VCC
        OG["GND"]
    end
    subgraph Button
        B1["side 1"]
        B2["side 2"]
    end
    P21 --- SDA
    P22 --- SCL
    V --- VCC
    G --- OG
    P12 --- B1
    G --- B2
```

1. In Wokwi, create a new ESP32 project and add the OLED and the button.
2. Paste the code from `esp32/blinkattend.ino`.
3. In the **Library Manager** tab, add **Adafruit SSD1306** and **Adafruit GFX Library**.
4. Press play. For a real ESP32, put your WiFi name and password in `ssid` and `password`.

### Step 6: Add the timetable and the students

1. Open `index.html` and sign in as the teacher.
2. **Subjects:** add each class with its time and days.
3. **Students → Register student:** fill in the details, then add 3 to 5 clear face
   photos: one from the front, one slightly to each side.
4. Wait for the face server to accept the photos. It says so if a photo has no clear face.

### Step 7: The first scan

1. Press the button during a class time.
2. The camera window opens. Look at it from about an arm's length.
3. When it says **blink your eyes**, blink.
4. It shows your name with **OK**, and the record appears on the dashboard.

---

## Daily use

| When | What to do |
|---|---|
| Before the first class | Start `python face_server.py` |
| Every class | Press the button. Press it again to stop the camera |
| After class | Nothing. Absent marks are added automatically |
| Holiday | Teacher page → **Attendance → Leave days → Mark as leave** |
| Wrong record | Teacher page → **Attendance log → Make present / Make absent** |

---

## Problems and fixes

| Problem | Fix |
|---|---|
| Camera does not open | Close other apps that use the camera. Check that the face server is running |
| "Not sure" or "Unknown" | Add more photos and stand facing the light |
| Blink is not noticed | Come closer and blink once, clearly |
| Dashboard says Offline | Check the database address in `index.html` and your internet |
| No Absent marks | The face server must be running. It catches up when started again |
| "ALREADY RUNNING" | Another face server window is open. Close that one |

---

## Project files

```
blinkattend/
├── index.html                  web dashboard
├── requirements.txt            Python libraries
├── esp32/
│   └── blinkattend.ino         button and OLED display
├── face_attendance/
│   ├── face_server.py          camera, attendance, automatic Absent
│   └── face_engine.py          face detection and blink check
└── docs/                       screenshots
```

---

## Limits

- This is a student project, tested with a few people and one laptop webcam.
- A **video** of a person blinking can still pass the blink check.
- The sign-in is made for a demo. Before using real student data, add Firebase
  Authentication and database rules, and get the students' permission for their photos.

**Next steps:** Firebase Authentication, a head-turn check against videos, and a
Raspberry Pi version with its own camera.

---

Made by **Yugabharathi T**, CSE (IoT) student.
The names and records in the screenshots are sample data.
