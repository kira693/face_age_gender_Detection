import os
import sys
import threading
import shutil

import cv2
import numpy as np
import dlib
import face_recognition


BASE_DIR = sys._MEIPASS if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))

def _ensure_file(filename: str) -> str:
    dest = os.path.join(os.getcwd(), filename)
    if not os.path.exists(dest):
        src = os.path.join(BASE_DIR, filename)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Required file not found: {src}")
        shutil.copy(src, dest)
    return dest

def _model(proto: str, caffemodel: str):
    return cv2.dnn.readNetFromCaffe(
        os.path.join(BASE_DIR, proto),
        os.path.join(BASE_DIR, caffemodel),
    )


print("[INFO] Loading models …")
landmarks_model_path = _ensure_file("shape_predictor_68_face_landmarks.dat")
shape_predictor = dlib.shape_predictor(landmarks_model_path)
face_dnn        = _model("deploy.prototxt", "res10_300x300_ssd_iter_140000.caffemodel")
age_net         = _model("age_deploy.prototxt",    "age_net.caffemodel")
gender_net      = _model("gender_deploy.prototxt", "gender_net.caffemodel")

AGE_BUCKETS    = ["(0-2)","(4-6)","(8-12)","(15-20)","(25-32)","(38-43)","(48-53)","(60-100)"]
GENDER_BUCKETS = ["Male", "Female"]
MEAN_VALUES    = (78.4263377603, 87.7689143744, 114.895847746)


def load_known_faces(faces_dir: str = BASE_DIR) -> dict:
    known: dict = {}
    for fname in os.listdir(faces_dir):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        path = os.path.join(faces_dir, fname)
        img  = face_recognition.load_image_file(path)
        encs = face_recognition.face_encodings(img)
        if encs:
            name = os.path.splitext(fname)[0].capitalize()
            known[name] = encs[0]
            print(f"  [+] Loaded known face: {name}")
    if not known:
        print("[WARN] No known faces loaded – all detections will show 'Unknown'.")
    return known

known_faces     = load_known_faces()
known_names     = list(known_faces.keys())
known_encodings = list(known_faces.values())


class CameraStream:
    def __init__(self, src: int = 0):
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {src}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.cap.read()
        self._lock   = threading.Lock()
        self._stop   = threading.Event()
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _update(self):
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            with self._lock:
                self.ret, self.frame = ret, frame

    def read(self):
        with self._lock:
            return self.ret, self.frame.copy() if self.ret else (False, None)

    def release(self):
        self._stop.set()
        self._thread.join()
        self.cap.release()


def predict_age_gender(face_bgr: np.ndarray) -> tuple[str, str]:
    blob = cv2.dnn.blobFromImage(face_bgr, 1.0, (227, 227), MEAN_VALUES)
    gender_net.setInput(blob)
    gender = GENDER_BUCKETS[gender_net.forward()[0].argmax()]
    age_net.setInput(blob)
    age = AGE_BUCKETS[age_net.forward()[0].argmax()]
    return gender, age


def draw_landmarks(frame: np.ndarray, gray: np.ndarray,
                   rect: dlib.rectangle, color=(180, 105, 255)) -> None:
    lm = shape_predictor(gray, rect)
    for i in range(68):
        cv2.circle(frame, (lm.part(i).x, lm.part(i).y), 2, color, -1)


def draw_label(frame: np.ndarray, text: str, x: int, y: int) -> None:
    font      = cv2.FONT_HERSHEY_SIMPLEX
    scale     = 0.72
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (x - 4, y - th - 8), (x + tw + 4, y + baseline), (20, 20, 20), -1)
    cv2.putText(frame, text, (x, y), font, scale, (0, 255, 180), thickness, cv2.LINE_AA)


PROCESS_EVERY_N = 3
SCALE_FACTOR    = 0.5
TOLERANCE       = 0.50

def run():
    stream = CameraStream(src=0)
    print("[INFO] Camera started. Press  Q  to quit.")

    frame_idx    = 0
    last_results: list[dict] = []

    while True:
        ret, frame = stream.read()
        if not ret:
            print("[ERROR] Frame capture failed.")
            break

        frame_idx += 1
        run_detection = (frame_idx % PROCESS_EVERY_N == 0)

        if run_detection:
            small = cv2.resize(frame, (0, 0), fx=SCALE_FACTOR, fy=SCALE_FACTOR)
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            locations = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, locations)

            last_results = []
            inv = 1.0 / SCALE_FACTOR

            for enc, (top, right, bottom, left) in zip(encodings, locations):
                top    = int(top    * inv)
                right  = int(right  * inv)
                bottom = int(bottom * inv)
                left   = int(left   * inv)

                name = "Unknown"
                if known_encodings:
                    dists = face_recognition.face_distance(known_encodings, enc)
                    best  = int(np.argmin(dists))
                    if dists[best] < TOLERANCE:
                        name = known_names[best]

                face_roi    = frame[max(0, top):bottom, max(0, left):right]
                gender, age = ("?", "?")
                if face_roi.size:
                    gender, age = predict_age_gender(face_roi)

                last_results.append({
                    "bbox":   (top, right, bottom, left),
                    "name":   name,
                    "gender": gender,
                    "age":    age,
                })

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for face in last_results:
            top, right, bottom, left = face["bbox"]
            name, gender, age        = face["name"], face["gender"], face["age"]

            box_color = (0, 220, 100) if name != "Unknown" else (60, 60, 220)
            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)

            rect = dlib.rectangle(left, top, right, bottom)
            draw_landmarks(frame, gray, rect)

            label = f"{name}  |  {gender}  |  Age {age}"
            draw_label(frame, label, left, top - 12)

        cv2.putText(frame, f"Faces: {len(last_results)}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("Face Recognition  |  Age  |  Gender  |  Landmarks    [Q] Quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    stream.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    run()