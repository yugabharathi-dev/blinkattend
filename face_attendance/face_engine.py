"""
Finds and encodes faces. Used by face_server.py, no need to start it yourself.

Encoding a face keeps Python busy for a moment. In the server's own process that
would freeze the camera video, so FaceEngine runs this same file as a second
process and talks to it through stdin/stdout.
"""
import os, pickle, struct, subprocess, sys, threading

import cv2
import dlib
import numpy as np
import face_recognition
from face_recognition.api import pose_predictor_68_point

# "hog" = fast, "cnn" = accurate (needs a GPU)
DETECT_MODEL = "hog"

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess_frame(frame):
    """Even out the lighting so encodings stay stable."""
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge((_clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

def find_faces(frame):
    """[((top, right, bottom, left), encoding)] in full-frame pixels."""
    rgb   = cv2.cvtColor(preprocess_frame(frame), cv2.COLOR_BGR2RGB)
    # Finding a face works on a half-size picture; recognising it uses the full one
    small = cv2.resize(rgb, None, fx=0.5, fy=0.5)
    locs  = [tuple(v*2 for v in loc) for loc in face_recognition.face_locations(
             small, number_of_times_to_upsample=1, model=DETECT_MODEL)]
    return list(zip(locs, face_recognition.face_encodings(rgb, locs)))


# ─────────────────────────────────────────────
#  BLINK CHECK — a photo can't blink
#  Every video frame the face is turned upright and laid over how it looked a
#  moment ago. Moving, tilting or lighting a photo changes the whole face. In a
#  blink only the eyes change, and they are back within a second.
# ─────────────────────────────────────────────
EYE_CHANGE = 0.13   # how much the eyes must change (lower = easier to pass)
EYES_ONLY  = 1.7    # and how many times more than brows, cheeks and nose

_STEADY = slice(17, 36)   # brows and nose: these points don't move in a blink

def _fit(src, dst):
    """2x3 matrix that shifts, turns and scales the points src onto dst."""
    a, b = src.mean(0), dst.mean(0)
    x, y = src - a, dst - b
    size = (x**2).sum()
    c, s = (x*y).sum() / size, (x[:,0]*y[:,1] - x[:,1]*y[:,0]).sum() / size
    turn = np.array([[c, -s], [s, c]])
    return np.column_stack([turn, b - turn @ a])

class BlinkTrack:
    """Follows one face through the video and notices its blinks."""
    def __init__(self, box):
        self.set_box(box)
        self.ref, self.usual, self.calm = None, None, []
        self.shut_since, self.shut_frames = None, 0
        self.peak = 0.0        # strongest eye change so far, for the log

    def set_box(self, box):
        top, right, bottom, left = box
        self.box, self.fresh = np.array([[left, top], [right, bottom]], float), True

    def step(self, gray, now):
        """Call for every frame. True at the moment a blink is complete."""
        (left, top), (right, bottom) = self.box
        shape = pose_predictor_68_point(gray, dlib.rectangle(int(left), int(top), int(right), int(bottom)))
        pts   = np.array([(p.x, p.y) for p in shape.parts()], float)
        if self.ref is None:   # upright copy of this face, eyes 64 pixels apart
            l, r = pts[36:42].mean(0), pts[42:48].mean(0)
            self.ref  = (pts - (l+r)/2) @ _fit(np.array([l, r]), np.array([[-32., 0], [32., 0]]))[:, :2].T + [80, 60]
            self.eyes = [self.ref[36:42].mean(0), self.ref[42:48].mean(0)]
        back = _fit(self.ref, pts)
        if self.fresh:
            self.rel, self.fresh = (self.box - back[:, 2]) @ np.linalg.inv(back[:, :2]).T, False
        self.box = self.rel @ back[:, :2].T + back[:, 2]   # where to look in the next frame

        face = cv2.warpAffine(gray, _fit(pts[_STEADY], self.ref[_STEADY]), (160, 130))
        face = cv2.GaussianBlur(face, (3, 3), 0).astype(np.float32)
        if self.usual is None:
            self.usual = face
            return False
        core = self.usual[24:104, 24:136]
        x, y = cv2.minMaxLoc(cv2.matchTemplate(face[16:112, 16:144], core, cv2.TM_CCOEFF_NORMED))[3]
        face = cv2.warpAffine(face, np.float32([[1, 0, 8-x], [0, 1, 8-y]]), (160, 130), borderMode=cv2.BORDER_REPLICATE)
        same = face[24:104, 24:136]
        contrast = core.std() + 1e-3
        face = (face - same.mean()) / (same.std() + 1e-3) * contrast + core.mean()   # same brightness
        diff = np.abs(face - self.usual) / contrast
        area = lambda cx, cy, w, h: float(diff[int(cy-h):int(cy+h), int(cx-w):int(cx+w)].mean())
        eye  = min(area(x, y, 13, 6) for x, y in self.eyes)          # both eyes must change
        rest = max([area(x, y-19, 14, 6) for x, y in self.eyes] +
                   [area(x, y+19, 12, 6) for x, y in self.eyes] + [area(80, 92, 16, 10)])

        blink, usual_eye = False, np.median(self.calm) if self.calm else 0
        if len(self.calm) >= 8 and eye > max(EYE_CHANGE, 2.5*usual_eye) and eye > EYES_ONLY*rest:
            if self.shut_since is None: self.shut_since, self.shut_frames = now, 0
            self.shut_frames += 1
            self.peak = max(self.peak, eye)
        elif self.shut_since is not None and eye < max(EYE_CHANGE*.7, 1.8*usual_eye):
            blink = self.shut_frames >= 2 and now - self.shut_since <= .7
            self.shut_since = None
        if self.shut_since is not None and now - self.shut_since > .8:   # not a blink: new usual look
            self.usual, self.calm, self.shut_since = face, [], None
        if self.shut_since is None:
            self.usual = .8*self.usual + .2*face
            self.calm  = (self.calm + [eye])[-24:]
        return blink


class LiveFaces:
    """Links blinks to students: the same face, recognised before and after its blink."""
    BLINK_VALID = 10    # seconds
    CHECKS_AFTER = 2    # the second one is surely from a frame taken after the blink

    def __init__(self):
        self.tracks = []

    def step(self, frame, now):
        if not self.tracks: return
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for t in self.tracks:
            if t.step(gray, now) and t.sid:
                t.blink_time, t.checks = now, 0
        self.tracks = [t for t in self.tracks if now - t.seen < 1.2]

    def find(self, box, now):
        """The track of this detected face (a new one if it wasn't followed yet)."""
        def overlap(t):
            top, right, bottom, left = box
            (l, tp), (r, b) = t.box
            both = max(0, min(right, r) - max(left, l)) * max(0, min(bottom, b) - max(top, tp))
            return both / ((right-left)*(bottom-top) + (r-l)*(b-tp) - both)
        best = max(self.tracks, key=overlap, default=None)
        if best is None or overlap(best) < .3:
            best = BlinkTrack(box)
            best.sid, best.blink_time, best.checks, best.since, best.told = None, None, 0, now, False
            self.tracks = (self.tracks + [best])[-6:]
        elif overlap(best) < .5: best.set_box(box)
        best.seen = now
        return best

    def is_live(self, track, sid, now):
        """Call for every check that recognised sid on this track."""
        if track.sid != sid:      # someone else, or a photo put in front: start again
            track.sid, track.blink_time, track.checks, track.since, track.told = sid, None, 0, now, False
        elif track.blink_time is not None:
            track.checks += 1
        return (track.blink_time is not None and now - track.blink_time < self.BLINK_VALID
                and track.checks >= self.CHECKS_AFTER)


class FaceEngine:
    """find_faces() in a second process. Restarts it if it ever dies."""
    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()

    def start(self):
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__)],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def find_faces(self, frame):
        with self.lock:
            self.start()
            try:
                self.proc.stdin.write(struct.pack("<II", *frame.shape[:2]) + frame.tobytes())
                self.proc.stdin.flush()
                size = struct.unpack("<I", self._read(4))[0]
                return pickle.loads(self._read(size))
            except Exception:
                self.stop()   # next call starts a fresh one
                raise

    def _read(self, size):
        data = self.proc.stdout.read(size)
        if len(data) < size: raise ConnectionError("face engine stopped")
        return data

    def stop(self):
        if self.proc: self.proc.kill()
        self.proc = None


def _serve():
    """Child process: frame in, faces out, until the server closes the pipe."""
    source, target = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr   # a stray print must not mix with the answers
    while True:
        head = source.read(8)
        if len(head) < 8: return
        h, w  = struct.unpack("<II", head)
        frame = np.frombuffer(source.read(h * w * 3), np.uint8).reshape(h, w, 3)
        try:
            faces = find_faces(frame)
        except Exception as e:
            print(f"Face check error: {e}", file=sys.stderr)
            faces = []
        data = pickle.dumps(faces)
        target.write(struct.pack("<I", len(data)) + data)
        target.flush()

if __name__ == "__main__":
    try:
        _serve()
    except KeyboardInterrupt:
        pass
