// BlinkAttend: ESP32 button and OLED display
#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET    -1
#define BUTTON_PIN    12

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

const char* ssid     = "Wokwi-GUEST";
const char* password = "";

const String FIREBASE_BASE    = "https://YOUR-PROJECT-default-rtdb.firebaseio.com";
const String FIREBASE_TRIGGER = FIREBASE_BASE + "/trigger.json";
const String FIREBASE_RESULT  = FIREBASE_BASE + "/result.json";

// Newer ESP32 cores refuse https links ("connection refused", code -1) unless
// this is set. setInsecure = encrypted, but the server's certificate is not checked.
// One connection is kept open, because opening a new one can take about 10 seconds.
WiFiClientSecure net;
HTTPClient http;
unsigned long lastRequest = 0;
const int KEEP_ALIVE_MS   = 10000;

// ── State machine ──
bool cameraRunning  = false;
volatile bool buttonPressed         = false;
volatile bool buttonWasUp           = true;
volatile unsigned long lastEdgeTime = 0;
unsigned long lastResultCheck = 0;
unsigned long lastResultTs    = 0;
unsigned long resultShowStart = 0;
bool showingResult            = false;

const int DEBOUNCE_MS    = 50;
const int POLL_MS        = 1500;
const int SHOW_RESULT_MS = 5000;  // show result 5s

// ══════════════════════════════
//  BUTTON — interrupt, so a quick press is not missed
//  even while the ESP32 is waiting for Firebase
// ══════════════════════════════
void IRAM_ATTR onButtonEdge() {
  unsigned long now = millis();
  bool settled = now - lastEdgeTime > DEBOUNCE_MS;   // false = contact bounce
  lastEdgeTime = now;
  // The first change after "up" is always a press. Reading the pin here is not
  // enough: a bounce can already have put it back to HIGH.
  if (settled && buttonWasUp) buttonPressed = true;
  buttonWasUp = digitalRead(BUTTON_PIN) == HIGH;
}

// ══════════════════════════════
//  DISPLAY HELPERS
// ══════════════════════════════
void drawHeader() {
  display.fillRect(0, 0, 128, 12, SSD1306_WHITE);
  display.setTextColor(SSD1306_BLACK);
  display.setTextSize(1);
  display.setCursor(20, 2);
  display.print("BLINK ATTEND");
  display.setTextColor(SSD1306_WHITE);
}

void showIdle() {
  display.clearDisplay();
  drawHeader();
  display.setTextSize(1);
  display.setCursor(22, 18);
  display.print("[ STANDBY ]");
  display.setCursor(8, 32);
  display.print("Press button to");
  display.setCursor(10, 46);
  display.print("start camera");
  display.display();
}

void showScanning() {
  display.clearDisplay();
  drawHeader();
  display.setTextSize(1);
  display.setCursor(18, 16);
  display.print("Camera ON");
  display.setCursor(5, 28);
  display.print("Scanning faces...");
  display.setCursor(5, 40);
  display.print("Look at camera!");
  display.setCursor(5, 52);
  display.print("Btn = STOP");
  display.display();
}

// ── PRESENT result with subject name ──
void showPresent(String name, String subject, String pct) {
  display.clearDisplay();
  drawHeader();

  // ✅ big
  display.setTextSize(2);
  display.setCursor(4, 14);
  display.print("OK PRESENT");

  // Name
  display.setTextSize(1);
  if (name.length() > 18) name = name.substring(0, 17) + ".";
  display.setCursor(0, 33);
  display.print(name);

  // Subject (which subject attendance marked)
  String subLine = subject;
  if (subLine.length() > 20) subLine = subLine.substring(0, 19) + ".";
  display.setCursor(0, 44);
  display.print(subLine);

  // Attendance % if available
  if (pct.length() > 0 && pct != "waiting") {
    display.setCursor(0, 55);
    display.print("Att: " + pct + "%");
  }

  display.display();
}

// ── ALREADY PRESENT — same subject already marked ──
void showAlreadyPresent(String name, String subject) {
  display.clearDisplay();
  drawHeader();

  display.setTextSize(1);
  display.setCursor(10, 15);
  display.print("Already Marked!");

  // Checkmark big
  display.setTextSize(2);
  display.setCursor(52, 25);
  display.print("V");

  display.setTextSize(1);
  if (name.length() > 18) name = name.substring(0, 17) + ".";
  display.setCursor(0, 44);
  display.print(name);

  String subLine = subject;
  if (subLine.length() > 20) subLine = subLine.substring(0, 19) + ".";
  display.setCursor(0, 55);
  display.print(subLine);

  display.display();
}

// ── LOW ATTENDANCE WARNING ──
void showLowAttWarning(String name, String subject, String pct) {
  display.clearDisplay();
  drawHeader();

  display.setTextSize(1);
  display.setCursor(20, 14);
  display.print("LOW ATT!");

  display.setCursor(0, 25);
  if (name.length() > 18) name = name.substring(0, 17) + ".";
  display.print(name);

  String subLine = subject;
  if (subLine.length() > 20) subLine = subLine.substring(0, 19) + ".";
  display.setCursor(0, 36);
  display.print(subLine);

  display.setCursor(0, 48);
  display.print("Att: " + pct + "% < 75%!");

  display.setCursor(0, 56);
  display.print("Please attend more");

  display.display();
}

// ── UNKNOWN FACE ──
void showUnknown() {
  display.clearDisplay();
  drawHeader();
  display.setTextSize(1);
  display.setCursor(15, 18);
  display.print("Unknown Face!");
  display.setCursor(5, 32);
  display.print("Not registered");
  display.setCursor(5, 44);
  display.print("Still scanning...");
  display.display();
}

// ── ERROR (webcam / save / network problem) ──
void showError(String msg) {
  display.clearDisplay();
  drawHeader();
  display.setTextSize(1);
  display.setCursor(45, 18);
  display.print("ERROR!");
  if (msg.length() > 20) msg = msg.substring(0, 19) + ".";
  display.setCursor(5, 36);
  display.print(msg);
  display.display();
}

void showMessage(const char* line1, const char* line2) {
  display.clearDisplay();
  drawHeader();
  display.setTextSize(1);
  display.setCursor(5, 22);
  display.print(line1);
  display.setCursor(5, 38);
  display.print(line2);
  display.display();
}

// ══════════════════════════════
//  WiFi
// ══════════════════════════════
void connectWiFi() {
  display.clearDisplay();
  drawHeader();
  display.setCursor(10, 20);
  display.print("Connecting WiFi");
  display.setCursor(25, 36);
  display.print("Please wait...");
  display.display();

  WiFi.begin(ssid, password);
  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 40) {
    delay(500); tries++;
  }
  if (WiFi.status() == WL_CONNECTED) {
    display.clearDisplay();
    drawHeader();
    display.setCursor(5, 22);
    display.print("WiFi Connected!");
    display.display();
    delay(1200);
  } else {
    display.clearDisplay();
    drawHeader();
    display.setCursor(18, 28);
    display.print("WiFi Failed!");
    display.display();
    delay(2000);
    ESP.restart();
  }
}

// ══════════════════════════════
//  JSON parser helpers
// ══════════════════════════════
String parseField(String payload, String key) {
  String search = "\"" + key + "\":\"";
  int idx = payload.indexOf(search);
  if (idx == -1) return "";
  int start = idx + search.length();
  int end   = payload.indexOf("\"", start);
  if (end == -1) return "";
  return payload.substring(start, end);
}

long parseTs(String payload) {
  String search = "\"ts\":";
  int idx = payload.indexOf(search);
  if (idx == -1) return 0;
  int start = idx + search.length();
  int end   = payload.indexOf(",", start);
  if (end == -1) end = payload.indexOf("}", start);
  if (end == -1) return 0;
  return payload.substring(start, end).toInt();
}

// ══════════════════════════════
//  FIREBASE REQUEST — returns the HTTP code, 200 = OK
// ══════════════════════════════
int firebase(const char* method, const String& url, String body, String& reply) {
  int code = -1;
  for (int attempt = 0; attempt < 2 && code < 0; attempt++) {
    if (attempt > 0) net.stop();   // old connection was dead: open a new one
    http.begin(net, url);
    http.setTimeout(8000);
    http.addHeader("Content-Type", "application/json");
    code  = http.sendRequest(method, body);
    reply = code > 0 ? http.getString() : "";
    http.end();
  }
  lastRequest = millis();
  return code;
}

// ══════════════════════════════
//  CAMERA ON
// ══════════════════════════════
void startCamera() {
  if (WiFi.status() != WL_CONNECTED) connectWiFi();
  Serial.println("📷 Camera ON...");

  showMessage("Starting camera...", "Please wait");

  // Clear old result, then send trigger continuous=true
  String reply;
  firebase("PUT", FIREBASE_RESULT, "{\"name\":\"\",\"status\":\"waiting\",\"period\":\"\",\"subjectName\":\"\",\"subjectCode\":\"\",\"pct\":\"\",\"alreadyMarked\":false,\"ts\":0}", reply);
  int code = firebase("PUT", FIREBASE_TRIGGER, "{\"scan\":true,\"continuous\":true,\"ts\":" + String(millis()) + "}", reply);
  if (code != 200) {
    Serial.println("❌ Trigger failed, code " + String(code));
    showError("Press again");
    delay(1500);
    showIdle();
    return;
  }

  cameraRunning  = true;
  showingResult  = false;
  lastResultTs   = 0;
  Serial.println("✅ Camera ON!");
  showScanning();
}

// ══════════════════════════════
//  CAMERA OFF
// ══════════════════════════════
void stopCamera() {
  Serial.println("🛑 Camera OFF...");
  String reply;
  int code = firebase("PUT", FIREBASE_TRIGGER, "{\"scan\":false,\"continuous\":false,\"ts\":" + String(millis()) + "}", reply);
  if (code != 200) {
    Serial.println("❌ Stop failed, code " + String(code));
    showError("Press again");
    delay(1500);
    showScanning();
    return;
  }
  cameraRunning = false;
  showingResult = false;
  Serial.println("✅ Camera OFF!");

  display.clearDisplay();
  drawHeader();
  display.setTextSize(1);
  display.setCursor(20, 22);
  display.print("Camera OFF");
  display.setCursor(8, 38);
  display.print("Press to restart");
  display.display();
  delay(1500);
  showIdle();
}

// ══════════════════════════════
//  Did the laptop close the camera? (Q key / webcam error)
//  Without this the next press would "stop" a closed camera.
// ══════════════════════════════
void checkCameraClosed() {
  if (!cameraRunning || WiFi.status() != WL_CONNECTED) return;
  String reply;
  if (firebase("GET", FIREBASE_TRIGGER, "", reply) == 200 && reply.indexOf("\"scan\":false") != -1) {
    cameraRunning = false;
    showingResult = false;
    Serial.println("🛑 Camera closed on laptop");
    showIdle();
  }
}

// ══════════════════════════════
//  POLL FIREBASE — check result
// ══════════════════════════════
void checkResult() {
  if (!cameraRunning) return;
  if (WiFi.status() != WL_CONNECTED) return;

  String payload;
  int code = firebase("GET", FIREBASE_RESULT, "", payload);

  if (code == 200) {
    Serial.println("📥 " + payload);

    String name        = parseField(payload, "name");
    String status      = parseField(payload, "status");
    String subject     = parseField(payload, "subjectName");
    String subCode     = parseField(payload, "subjectCode");
    String period      = parseField(payload, "period");
    String pct         = parseField(payload, "pct");        // attendance %
    long   ts          = parseTs(payload);

    // alreadyMarked — boolean field
    bool alreadyMarked = (payload.indexOf("\"alreadyMarked\":true") != -1);

    bool isNew   = (ts > 0 && ts != (long)lastResultTs);
    bool isValid = (status == "Present" || status == "Unknown" || status == "Error");

    if (isNew && isValid) {
      lastResultTs    = ts;
      showingResult   = true;
      resultShowStart = millis();

      if (status == "Present" && name.length() > 0) {

        // Best subject label: subjectName > subCode > period
        String dispSub = "";
        if (subject.length() > 0 && subject != "waiting") {
          dispSub = subject;
          if (subCode.length() > 0) dispSub = subCode + " " + subject;
        } else if (period.length() > 0 && period != "waiting") {
          dispSub = period;
        } else {
          dispSub = "Class";
        }

        Serial.println("✅ PRESENT: " + name + " | " + dispSub + " | pct=" + pct);

        if (alreadyMarked) {
          // Already marked — show different screen
          showAlreadyPresent(name, dispSub);
          Serial.println("ℹ️  Already marked today for this subject");
        } else {
          // New mark
          // Check if low attendance
          int pctInt = pct.toInt();
          if (pct.length() > 0 && pctInt > 0 && pctInt < 75) {
            // Show low attendance warning first
            showLowAttWarning(name, dispSub, pct);
            Serial.println("⚠️  Low attendance: " + pct + "%");
          } else {
            showPresent(name, dispSub, pct);
          }
        }

      } else if (status == "Unknown") {
        showUnknown();
        Serial.println("❓ Unknown face");
      } else if (status == "Error") {
        showError(subject);
        Serial.println("❌ Error: " + subject);
      }
    }
  }

  // After SHOW_RESULT_MS → back to scanning
  if (showingResult && (millis() - resultShowStart > SHOW_RESULT_MS)) {
    showingResult = false;
    showScanning();
  }
}

// ══════════════════════════════
//  SETUP
// ══════════════════════════════
void setup() {
  Serial.begin(115200);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  net.setInsecure();

  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("❌ OLED failed!");
    while(1);
  }

  display.clearDisplay();
  drawHeader();
  display.setTextSize(1);
  display.setCursor(15, 22);
  display.print("BlinkAttend");
  display.setCursor(5, 36);
  display.print("Face Recognition");
  display.display();
  delay(1000);

  connectWiFi();
  showMessage("Connecting Firebase", "Please wait...");
  String reply;
  int code = firebase("GET", FIREBASE_TRIGGER, "", reply);
  if (code == 200) Serial.println("✅ Firebase connected");
  else             Serial.println("❌ Firebase not reachable, code " + String(code));
  showIdle();
  attachInterrupt(digitalPinToInterrupt(BUTTON_PIN), onButtonEdge, CHANGE);

  Serial.println("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
  Serial.println("  ESP32 Ready!");
  Serial.println("  1st press → Camera ON");
  Serial.println("  2nd press → Camera OFF");
  Serial.println("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
}

// ══════════════════════════════
//  LOOP
// ══════════════════════════════
void loop() {

  // ── Button ──
  if (millis() - lastEdgeTime > DEBOUNCE_MS) buttonWasUp = digitalRead(BUTTON_PIN) == HIGH;
  if (buttonPressed) {
    if (!cameraRunning) startCamera();
    else                stopCamera();
    buttonPressed = false;   // ignore impatient extra presses meanwhile
  }

  // ── Poll Firebase when camera ON ──
  if (cameraRunning) {
    unsigned long now = millis();
    if (now - lastResultCheck > POLL_MS) {
      lastResultCheck = now;
      checkResult();
      if (!showingResult) {
        showScanning();
        checkCameraClosed();
      }
    }
  }

  // ── Standby: keep the connection open so the next press is quick ──
  else if (WiFi.status() == WL_CONNECTED && millis() - lastRequest > KEEP_ALIVE_MS) {
    String reply;
    firebase("GET", FIREBASE_TRIGGER, "", reply);
  }

  // ── Serial commands ──
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if      (cmd == "SCAN" && !cameraRunning) startCamera();
    else if (cmd == "STOP" && cameraRunning)  stopCamera();
    else if (cmd == "STATUS") Serial.println(cameraRunning ? "Camera: ON" : "Camera: OFF");
  }

  delay(50);
}
