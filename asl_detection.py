import argparse
import csv
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LETTERS = list("ABCDST")
DATASET_DIR = Path("asl_dataset")
LANDMARK_CSV = Path("landmarks.csv")
MODEL_PATH = Path("asl_svm_model.pkl")
ENCODER_PATH = Path("label_encoder.pkl")

CLIPS_PER_LETTER = 10
CLIP_DURATION = 3
FPS_TARGET = 20
COUNTDOWN = 3

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
HAND_FEATURE_COUNT = 63
SMOOTHING_WINDOW = 10


if not hasattr(mp, "solutions"):
    raise SystemExit(
        "This script needs the classic MediaPipe 'solutions' API, but the "
        f"current interpreter loaded mediapipe {getattr(mp, '__version__', 'unknown')} "
        f"from {getattr(mp, '__file__', 'unknown')}.\n\n"
        "Use the project Python environment instead:\n"
        r"  .\.venv\Scripts\python.exe .\asl_detection.py --mode predict"
    )


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def get_hand_detector(static=False):
    """Create a MediaPipe hand detector for one visible hand."""
    return mp_hands.Hands(
        static_image_mode=static,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )


def configure_camera(camera):
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)


def open_camera():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        sys.exit("Cannot open webcam.")

    configure_camera(camera)
    return camera


def extract_landmarks(frame, detector):
    """
    Return 63 normalized hand-landmark values, or None when no hand is found.

    MediaPipe gives 21 landmarks with x/y/z coordinates. The points are moved so
    the wrist is the origin, then scaled to make predictions less sensitive to
    hand size and camera distance.
    """
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False
    results = detector.process(rgb_frame)

    if not results.multi_hand_landmarks:
        return None

    landmarks = results.multi_hand_landmarks[0].landmark
    points = np.array([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32)

    points -= points[0]
    points /= np.max(np.abs(points)) + 1e-9

    return points.flatten()


def draw_hand_landmarks(frame, hand_landmarks):
    mp_drawing.draw_landmarks(
        frame,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_styles.get_default_hand_landmarks_style(),
        mp_styles.get_default_hand_connections_style(),
    )


def put_label(frame, text, pos=(30, 60), color=(0, 255, 0), size=1.8, thick=3):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick + 2)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, thick)


def draw_progress_bar(frame, value, total, pos_y=30, color=(0, 200, 255)):
    _, frame_width = frame.shape[:2]
    bar_width = int(frame_width * 0.7)
    start_x = int(frame_width * 0.15)
    filled_width = int(bar_width * value / max(total, 1))

    cv2.rectangle(frame, (start_x, pos_y), (start_x + bar_width, pos_y + 20), (60, 60, 60), -1)
    cv2.rectangle(frame, (start_x, pos_y), (start_x + filled_width, pos_y + 20), color, -1)


def print_box(title, lines):
    border = "=" * 48
    print(f"\n{border}")
    print(title)
    for line in lines:
        print(line)
    print(f"{border}\n")


def user_pressed_quit():
    return cv2.waitKey(1) & 0xFF == ord("q")


# ---------------------------------------------------------------------------
# Mode 1: collect training clips
# ---------------------------------------------------------------------------

def collect():
    """Record short webcam clips for each configured ASL letter."""
    DATASET_DIR.mkdir(exist_ok=True)
    camera = open_camera()

    print_box(
        "ASL Dataset Collector (A-D, S-T)",
        [
            f"{CLIPS_PER_LETTER} clips x {CLIP_DURATION}s per letter",
            "Press SPACE to start each clip.",
            "Press Q at any time to quit.",
        ],
    )

    with get_hand_detector() as detector:
        for letter in LETTERS:
            letter_dir = DATASET_DIR / letter
            letter_dir.mkdir(exist_ok=True)

            clips_already_saved = len(list(letter_dir.glob("*.avi")))
            clips_needed = CLIPS_PER_LETTER - clips_already_saved

            if clips_needed <= 0:
                print(f"Letter {letter}: already have {clips_already_saved} clips. Skipping.")
                continue

            print(f"\nLetter {letter}: need {clips_needed} more clips.")
            print("Get your hand ready, then press SPACE to record.\n")

            for clip_number in range(clips_already_saved, clips_already_saved + clips_needed):
                if not wait_for_record_key(camera, detector, letter, clip_number):
                    camera.release()
                    cv2.destroyAllWindows()
                    print("\nQuit by user.")
                    return

                show_countdown(camera)
                record_clip(camera, letter_dir, letter, clip_number)

    camera.release()
    cv2.destroyAllWindows()
    print("\nCollection complete.\n")


def wait_for_record_key(camera, detector, letter, clip_number):
    """Show the live preview until the user presses SPACE or Q."""
    while True:
        ok, frame = camera.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        display = frame.copy()

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb_frame)
        if results.multi_hand_landmarks:
            draw_hand_landmarks(display, results.multi_hand_landmarks[0])

        put_label(display, f"Letter: {letter}", (20, 60), (0, 220, 255))
        put_label(display, f"Clip {clip_number + 1}/{CLIPS_PER_LETTER}", (20, 110), (200, 200, 200), 1.0, 2)
        put_label(display, "SPACE = record  |  Q = quit", (20, 155), (180, 180, 180), 0.7, 2)
        draw_progress_bar(display, clip_number, CLIPS_PER_LETTER)

        cv2.imshow("ASL Collector", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            return True
        if key == ord("q"):
            return False


def show_countdown(camera):
    for number in range(COUNTDOWN, 0, -1):
        end_time = time.time() + 1
        while time.time() < end_time:
            ok, frame = camera.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            display = frame.copy()
            put_label(display, str(number), (300, 280), (0, 80, 255), 5, 8)
            cv2.imshow("ASL Collector", display)
            cv2.waitKey(1)


def record_clip(camera, letter_dir, letter, clip_number):
    output_path = str(letter_dir / f"clip_{clip_number:03d}.avi")
    codec = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(output_path, codec, FPS_TARGET, (FRAME_WIDTH, FRAME_HEIGHT))

    start_time = time.time()
    while time.time() - start_time < CLIP_DURATION:
        ok, frame = camera.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        writer.write(frame)

        elapsed = time.time() - start_time
        display = frame.copy()
        put_label(display, f"REC  {letter}", (20, 60), (0, 0, 255))
        draw_progress_bar(display, elapsed, CLIP_DURATION, color=(0, 0, 255))
        cv2.imshow("ASL Collector", display)
        cv2.waitKey(1)

    writer.release()
    print(f"Saved -> {output_path}")


# ---------------------------------------------------------------------------
# Mode 2: extract features and train the model
# ---------------------------------------------------------------------------

def extract_features_from_dataset():
    """Read recorded clips, extract hand landmarks, and save them to CSV."""
    if not DATASET_DIR.exists():
        sys.exit(f"Dataset folder '{DATASET_DIR}' not found. Run --mode collect first.")

    print("\nExtracting landmarks from video clips...")
    rows = []
    skipped_frames = 0

    detector = get_hand_detector(static=False)

    for letter in LETTERS:
        letter_dir = DATASET_DIR / letter
        clips = list(letter_dir.glob("*.avi")) if letter_dir.exists() else []
        if not clips:
            print(f"No clips for letter {letter}. Skipping.")
            continue

        for clip_path in clips:
            camera = cv2.VideoCapture(str(clip_path))
            while True:
                ok, frame = camera.read()
                if not ok:
                    break

                features = extract_landmarks(frame, detector)
                if features is None:
                    skipped_frames += 1
                else:
                    rows.append([letter] + features.tolist())

            camera.release()

        print(f"{letter}: {len(clips)} clips processed")

    detector.close()

    if not rows:
        sys.exit("No landmarks extracted. Check your dataset.")

    with open(LANDMARK_CSV, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["label"] + [f"f{i}" for i in range(HAND_FEATURE_COUNT)])
        writer.writerows(rows)

    print(f"\n{len(rows)} frames extracted ({skipped_frames} frames skipped: no hand detected)")
    print(f"Saved -> {LANDMARK_CSV}\n")
    return rows


def train():
    """Train an SVM model from the extracted hand-landmark features."""
    if not LANDMARK_CSV.exists():
        extract_features_from_dataset()

    print("Loading feature CSV...")
    data = np.genfromtxt(LANDMARK_CSV, delimiter=",", skip_header=1, dtype=str)
    labels_raw = data[:, 0]
    features = data[:, 1:].astype(np.float32)

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels_raw)

    print(f"Dataset: {features.shape[0]} samples x {features.shape[1]} features")
    print(f"Classes: {list(label_encoder.classes_)}\n")

    features_train, features_test, labels_train, labels_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        stratify=labels,
        random_state=42,
    )

    model_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
        ]
    )

    param_grid = {
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale", "auto", 0.01, 0.001],
    }
    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("Running GridSearchCV. This can take a minute or two...")
    grid_search = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(features_train, labels_train)

    best_model = grid_search.best_estimator_
    print(f"\nBest params: {grid_search.best_params_}")
    print(f"CV accuracy: {grid_search.best_score_:.4f}")

    predictions = best_model.predict(features_test)
    accuracy = np.mean(predictions == labels_test)
    print(f"\nTest accuracy: {accuracy:.4f}\n")
    print("Classification report:")
    print(classification_report(labels_test, predictions, target_names=label_encoder.classes_))

    matrix = confusion_matrix(labels_test, predictions)
    print("Confusion matrix (rows=true, cols=pred):")
    header = "      " + "  ".join(f"{label:^3}" for label in label_encoder.classes_)
    print(header)
    for row_index, row in enumerate(matrix):
        row_text = "  ".join(f"{value:3d}" for value in row)
        print(f"  {label_encoder.classes_[row_index]}  [ {row_text} ]")

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    print(f"\nModel saved -> {MODEL_PATH}")
    print(f"Encoder saved -> {ENCODER_PATH}\n")


# ---------------------------------------------------------------------------
# Mode 3: live prediction
# ---------------------------------------------------------------------------

def predict():
    """Run real-time ASL prediction from the webcam."""
    if not MODEL_PATH.exists():
        sys.exit("Model not found. Run --mode train first.")
    if not ENCODER_PATH.exists():
        sys.exit("Label encoder not found. Run --mode train first.")

    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    camera = open_camera()

    print_box(
        "ASL Live Predictor (A-D, S-T)",
        ["Press Q to quit."],
    )

    recent_predictions = []
    recent_confidences = []

    with get_hand_detector() as detector:
        while True:
            ok, frame = camera.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            display = frame.copy()

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = detector.process(rgb_frame)

            if results.multi_hand_landmarks:
                draw_hand_landmarks(display, results.multi_hand_landmarks[0])

                features = extract_landmarks(frame, detector)
                if features is not None:
                    probabilities = model.predict_proba([features])[0]
                    best_index = np.argmax(probabilities)
                    letter = label_encoder.inverse_transform([best_index])[0]
                    confidence = probabilities[best_index]

                    recent_predictions.append(letter)
                    recent_confidences.append(confidence)
                    if len(recent_predictions) > SMOOTHING_WINDOW:
                        recent_predictions.pop(0)
                        recent_confidences.pop(0)

                    voted_letter = Counter(recent_predictions).most_common(1)[0][0]
                    average_confidence = float(np.mean(recent_confidences))
                    confidence_color = color_for_confidence(average_confidence)

                    put_label(display, voted_letter, (30, 90), confidence_color, 3.5, 6)
                    put_label(display, f"{average_confidence * 100:.1f}%", (30, 150), confidence_color, 1.4, 3)
                    draw_probability_bars(display, probabilities, label_encoder.classes_, voted_letter, label_encoder)
            else:
                recent_predictions.clear()
                recent_confidences.clear()
                put_label(display, "No hand", (30, 90), (80, 80, 80), 1.5, 2)

            put_label(display, "ASL A-D/S-T Detector | Q=quit", (10, 470), (200, 200, 200), 0.55, 1)
            cv2.imshow("ASL Predictor", display)
            if user_pressed_quit():
                break

    camera.release()
    cv2.destroyAllWindows()
    print("Bye.\n")


def color_for_confidence(confidence):
    if confidence > 0.75:
        return (0, 220, 0)
    if confidence > 0.50:
        return (0, 200, 255)
    return (0, 80, 255)


def draw_probability_bars(display, probabilities, classes, selected_letter, label_encoder):
    bar_height = 80
    bar_width = display.shape[1] // len(classes)

    for class_index, class_name in enumerate(classes):
        probability = probabilities[label_encoder.transform([class_name])[0]]
        left = class_index * bar_width
        height = int(bar_height * probability)
        top = display.shape[0] - height
        color = (0, 200, 0) if class_name == selected_letter else (100, 100, 100)

        cv2.rectangle(display, (left, top), (left + bar_width - 2, display.shape[0]), color, -1)
        cv2.putText(
            display,
            class_name,
            (left + 5, display.shape[0] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="ASL hand-sign detection for A-D and S-T using MediaPipe + SVM"
    )
    parser.add_argument(
        "--mode",
        choices=["collect", "train", "predict"],
        required=True,
        help=(
            "collect = record webcam clips | "
            "train = extract features and train SVM | "
            "predict = live webcam inference"
        ),
    )
    args = parser.parse_args()

    if args.mode == "collect":
        collect()
    elif args.mode == "train":
        train()
    elif args.mode == "predict":
        predict()


if __name__ == "__main__":
    main()
