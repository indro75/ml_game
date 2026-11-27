import math
import re
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
FACES_DIR = BASE_DIR / "faces"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
YUNET_MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

HAND_MODEL_PATH = BASE_DIR / "hand_landmarker.task"
YUNET_MODEL_PATH = BASE_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = BASE_DIR / "face_recognition_sface_2021dec.onnx"

# Official OpenCV Zoo SFace cosine similarity threshold (higher = more similar)
FACE_COSINE_THRESHOLD = 0.363
MAX_REFERENCE_DIM = 1280
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# (MCP, PIP, DIP, TIP) landmark indices for Index, Middle, Ring, Pinky
FINGER_JOINTS = (
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)


def ensure_model(model_path: Path, url: str) -> Path:
    """Download model if missing or invalid (e.g., partial file or Git LFS pointer)."""
    if model_path.exists() and model_path.stat().st_size > 1024:
        with model_path.open("rb") as f:
            header = f.read(32)
        if not header.startswith(b"version https://git-lfs"):
            return model_path

    tmp_path = model_path.with_suffix(model_path.suffix + ".tmp")
    print(f"Downloading model to {model_path}...")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(model_path)
    return model_path


def pixel_dist(a, b, width: int, height: int) -> float:
    return math.hypot((a.x - b.x) * width, (a.y - b.y) * height)


def count_fingers(landmarks, width: int, height: int) -> int:
    """Count raised fingers (0-5) for one hand regardless of tilt or palm/back orientation."""
    wrist = landmarks[0]
    count = 0

    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]
    pinky_mcp = landmarks[17]
    if (
        pixel_dist(thumb_tip, pinky_mcp, width, height)
        > pixel_dist(thumb_ip, pinky_mcp, width, height)
        and pixel_dist(thumb_tip, wrist, width, height)
        > pixel_dist(thumb_ip, wrist, width, height)
    ):
        count += 1

    for _, pip_id, dip_id, tip_id in FINGER_JOINTS:
        tip_to_wrist = pixel_dist(landmarks[tip_id], wrist, width, height)
        if (
            tip_to_wrist > pixel_dist(landmarks[pip_id], wrist, width, height)
            and tip_to_wrist > pixel_dist(landmarks[dip_id], wrist, width, height)
        ):
            count += 1

    return count


def resize_max_dim(image: np.ndarray, max_dim: int = MAX_REFERENCE_DIM) -> np.ndarray:
    """Downscale large images so YuNet detection stays fast and bounded."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image
    scale = max_dim / longest
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def detect_faces(face_detector: cv2.FaceDetectorYN, image: np.ndarray) -> np.ndarray:
    """Detect faces in BGR image and return array of shape (N, 15) or empty array."""
    h, w = image.shape[:2]
    face_detector.setInputSize((w, h))
    _, faces = face_detector.detect(image)
    return faces if faces is not None else np.empty((0, 15), dtype=np.float32)


def extract_face_feature(
    face_recognizer: cv2.FaceRecognizerSF, image: np.ndarray, face_row: np.ndarray
) -> np.ndarray:
    aligned = face_recognizer.alignCrop(image, face_row)
    return face_recognizer.feature(aligned)


def load_face_gallery(
    faces_dir: Path,
    face_detector: cv2.FaceDetectorYN,
    face_recognizer: cv2.FaceRecognizerSF,
) -> dict[str, list[np.ndarray]]:
    """Load reference embeddings from faces/<Name>.jpg and faces/<Name>/*.jpg."""
    gallery: dict[str, list[np.ndarray]] = {}
    if not faces_dir.exists():
        return gallery

    candidates: list[tuple[str, Path]] = []
    for entry in sorted(faces_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
            candidates.append((entry.stem, entry))
        elif entry.is_dir():
            for img_path in sorted(entry.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                    candidates.append((entry.name, img_path))

    for person_name, img_path in candidates:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Warning: Could not read image {img_path}")
            continue
        image = resize_max_dim(image)
        faces = detect_faces(face_detector, image)
        if len(faces) == 0:
            print(f"Warning: No face found in {img_path}")
            continue
        feature = extract_face_feature(face_recognizer, image, faces[0])
        gallery.setdefault(person_name, []).append(feature)

    if gallery:
        summary = ", ".join(f"{name} ({len(embs)})" for name, embs in gallery.items())
        print(f"Loaded known faces: {summary}")
    else:
        print(f"No enrolled faces found in {faces_dir}. Press 'E' in the webcam window to enroll.")

    return gallery


def identify_face(
    face_recognizer: cv2.FaceRecognizerSF,
    feature: np.ndarray,
    gallery: dict[str, list[np.ndarray]],
    threshold: float = FACE_COSINE_THRESHOLD,
) -> tuple[str, float]:
    """Return (name, cosine_score) for the closest enrolled face, or ('Unknown', best_score)."""
    best_name = "Unknown"
    best_score = -1.0

    for name, embeddings in gallery.items():
        for ref_feature in embeddings:
            score = face_recognizer.match(
                feature, ref_feature, cv2.FaceRecognizerSF_FR_COSINE
            )
            if score > best_score:
                best_score = score
                best_name = name

    if best_score >= threshold:
        return best_name, best_score
    return "Unknown", max(best_score, 0.0)


def sanitize_person_name(name: str) -> str:
    cleaned = re.sub(r"[^\w\- ]+", "", name).strip()
    return re.sub(r"\s+", " ", cleaned)


def save_enrolled_face(
    faces_dir: Path,
    person_name: str,
    clean_frame: np.ndarray,
    face_row: np.ndarray,
) -> Path:
    """Save a padded face crop under faces/<person_name>/ for future runs."""
    x, y, w, h = face_row[:4].astype(int)
    frame_h, frame_w = clean_frame.shape[:2]
    pad_x = int(w * 0.5)
    pad_y = int(h * 0.5)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(frame_w, x + w + pad_x)
    y2 = min(frame_h, y + h + pad_y)
    crop = clean_frame[y1:y2, x1:x2]

    person_dir = faces_dir / person_name
    person_dir.mkdir(parents=True, exist_ok=True)
    ms = int((time.time() % 1) * 1000)
    out_path = person_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{ms:03d}.jpg"
    cv2.imwrite(str(out_path), crop)
    return out_path


def draw_face_box(
    frame: np.ndarray, face_row: np.ndarray, name: str, score: float
) -> None:
    x, y, w, h = face_row[:4].astype(int)
    recognized = name != "Unknown"
    color = (0, 220, 0) if recognized else (0, 165, 255)
    label = f"{name} ({score:.2f})" if recognized else "Unknown"

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    text_y = max(th + 10, y)
    cv2.rectangle(frame, (x, text_y - th - 10), (x + tw + 10, text_y), color, -1)
    cv2.putText(
        frame,
        label,
        (x + 5, text_y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def draw_hud(
    frame: np.ndarray,
    total_fingers: int,
    face_names: list[str],
    status_msg: str,
) -> None:
    height, width = frame.shape[:2]
    faces_text = ", ".join(face_names) if face_names else "None"

    cv2.putText(
        frame,
        f"Fingers: {total_fingers}  |  Faces: {faces_text}",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    footer = "[E] Enroll face   [Q / Esc] Quit"
    if status_msg:
        footer = f"{status_msg}   |   {footer}"
    cv2.putText(
        frame,
        footer,
        (20, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def draw_enroll_overlay(frame: np.ndarray, face_row: np.ndarray, typed_name: str) -> None:
    display = frame.copy()
    x, y, w, h = face_row[:4].astype(int)
    cv2.rectangle(display, (x, y), (x + w, y + h), (255, 200, 0), 2)

    width = display.shape[1]
    cv2.rectangle(display, (0, 0), (width, 85), (25, 25, 25), -1)
    cv2.putText(
        display,
        "Enroll face - type name, ENTER to save, ESC to cancel:",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        display,
        f"> {typed_name}_",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imshow("Finger & Face Recognition", display)


def main() -> None:
    hand_model = ensure_model(HAND_MODEL_PATH, HAND_MODEL_URL)
    yunet_model = ensure_model(YUNET_MODEL_PATH, YUNET_MODEL_URL)
    sface_model = ensure_model(SFACE_MODEL_PATH, SFACE_MODEL_URL)

    face_detector = cv2.FaceDetectorYN.create(
        model=str(yunet_model),
        config="",
        input_size=(320, 320),
        score_threshold=0.85,
        nms_threshold=0.3,
        top_k=5000,
    )
    face_recognizer = cv2.FaceRecognizerSF.create(model=str(sface_model), config="")
    gallery = load_face_gallery(FACES_DIR, face_detector, face_recognizer)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    mp_drawing = mp.tasks.vision.drawing_utils
    mp_drawing_styles = mp.tasks.vision.drawing_styles
    hand_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hand_model)),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    last_ts_ms = -1
    enrolling = False
    enroll_frame: np.ndarray | None = None
    enroll_face_row: np.ndarray | None = None
    enroll_feature: np.ndarray | None = None
    typed_name = ""
    status_msg = ""
    status_until = 0.0

    try:
        with HandLandmarker.create_from_options(hand_options) as hand_landmarker:
            while cap.isOpened():
                if enrolling and enroll_frame is not None and enroll_face_row is not None:
                    draw_enroll_overlay(enroll_frame, enroll_face_row, typed_name)
                    key = cv2.waitKey(30) & 0xFF
                    if key == 27:  # Esc cancels enrollment
                        enrolling = False
                        typed_name = ""
                        status_msg = "Enrollment cancelled"
                        status_until = time.monotonic() + 2.5
                    elif key in (13, 10):  # Enter saves
                        safe_name = sanitize_person_name(typed_name)
                        if safe_name and enroll_feature is not None:
                            save_enrolled_face(FACES_DIR, safe_name, enroll_frame, enroll_face_row)
                            gallery.setdefault(safe_name, []).append(enroll_feature)
                            status_msg = f"Enrolled: {safe_name}"
                        else:
                            status_msg = "Invalid empty name"
                        status_until = time.monotonic() + 3.0
                        enrolling = False
                        typed_name = ""
                    elif key in (8, 127):  # Backspace
                        typed_name = typed_name[:-1]
                    elif 32 <= key <= 126 and len(typed_name) < 32:
                        typed_name += chr(key)
                    continue

                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)  # Mirror for natural webcam view
                clean_frame = frame.copy()
                height, width = frame.shape[:2]

                # 1. Face detection & recognition
                faces = detect_faces(face_detector, clean_frame)
                detected_names: list[str] = []
                for face_row in faces:
                    feature = extract_face_feature(face_recognizer, clean_frame, face_row)
                    name, score = identify_face(face_recognizer, feature, gallery)
                    detected_names.append(name)
                    draw_face_box(frame, face_row, name, score)

                # 2. Hand landmark detection & finger counting
                rgb_frame = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000))
                last_ts_ms = ts_ms

                hand_result = hand_landmarker.detect_for_video(mp_image, ts_ms)
                total_fingers = 0
                if hand_result.hand_landmarks:
                    for idx, hand_landmarks in enumerate(hand_result.hand_landmarks):
                        mp_drawing.draw_landmarks(
                            image=frame,
                            landmark_list=hand_landmarks,
                            connections=hand_connections,
                            landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
                            connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style(),
                        )

                        fingers = count_fingers(hand_landmarks, width, height)
                        total_fingers += fingers

                        hand_label = (
                            hand_result.handedness[idx][0].category_name
                            if idx < len(hand_result.handedness) and hand_result.handedness[idx]
                            else "Hand"
                        )
                        wx = int(hand_landmarks[0].x * width)
                        wy = int(hand_landmarks[0].y * height)
                        cv2.putText(
                            frame,
                            f"{hand_label}: {fingers}",
                            (max(10, wx - 40), max(30, wy + 30)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )

                active_status = status_msg if time.monotonic() < status_until else ""
                draw_hud(frame, total_fingers, detected_names, active_status)

                cv2.imshow("Finger & Face Recognition", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("e"), ord("E")):
                    if len(faces) == 0:
                        status_msg = "No face detected to enroll"
                        status_until = time.monotonic() + 2.5
                    else:
                        # Pick the largest detected face
                        best_face = max(faces, key=lambda r: r[2] * r[3])
                        enroll_frame = clean_frame
                        enroll_face_row = best_face
                        enroll_feature = extract_face_feature(
                            face_recognizer, clean_frame, best_face
                        )
                        typed_name = ""
                        enrolling = True
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
