"""
live_demo.py - live webcam version of the Sign2Bangla demo.

Opens a video window, finds the hand in every frame with MediaPipe, draws the 21 landmarks
and shows the sign predicted by the final landmark SVM (models/svm_final.joblib),
with the Bangla letter next to the sign number (needs app/class_names.csv and a Bangla font).

Run from ~/Sign2Bangla (with the virtual environment active):
    python app/live_demo.py

Keys in the video window:   q or Esc = quit    m = mirror the camera image for the model (other hand)
"""

import csv
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = Path(__file__).resolve().parent.parent

# The saved SVM model needs landmark_features when it is loaded.
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))
import landmark_features  # noqa: F401

MODEL_PATH = PROJECT_DIR / "models" / "svm_final.joblib"
NAMES_PATH = PROJECT_DIR / "app" / "class_names.csv"

# Fonts that can draw Bangla letters. Put your own file at app/bangla_font.ttf if none of these works
# (for example the free "Noto Sans Bengali" font).
FONT_CANDIDATES = [
    PROJECT_DIR / "app/bangla_font.ttf",
    Path("/System/Library/Fonts/KohinoorBangla.ttc"),
    Path("/System/Library/Fonts/Supplemental/Bangla MN.ttc"),
    Path("/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttc"),
    Path("/Library/Fonts/Arial Unicode.ttf"),
]

# Colours and finger groups (palm red/gray, one colour per finger)
GRAY, RED = (128, 128, 128), (255, 48, 48)
PEACH, PURPLE, YELLOW, GREEN, BLUE = (
    255, 229, 180), (128, 64, 128), (255, 204, 0), (48, 255, 48), (21, 101, 192)
PALM_LINES = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
FINGERS = [
    (PEACH, [1, 2, 3, 4]),
    (PURPLE, [5, 6, 7, 8]),
    (YELLOW, [9, 10, 11, 12]),
    (GREEN, [13, 14, 15, 16]),
    (BLUE, [17, 18, 19, 20]),
]
PALM_POINTS = [0, 1, 5, 9, 13, 17]


def load_letter_names():
    # class number -> Bangla letter(s), taken from app/class_names.csv ("letter (Sign N)" -> "letter")
    names = {}
    if NAMES_PATH.exists():
        with open(NAMES_PATH, encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                names[int(row["label"])] = row["name"].split(
                    " (Sign")[0].strip()
    return names


def load_bangla_font(size):
    for path in FONT_CANDIDATES:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size), path
            except OSError:
                continue
    return None, None


def draw_letter(output_bgr, text, font):
    # Draw the Bangla letter on the (already mirrored) picture, so the letter itself is not mirrored.
    image = Image.fromarray(cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(image).text((20, 8), text, font=font, fill=(255, 255, 255),
                               stroke_width=3, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def to_4x3_frame(image):
    # Same geometry as the training photos (640 x 480): pad to 4:3 without distorting the hand, then resize.
    width, height = image.size
    target = 4 / 3
    if width / height > target:
        new_w, new_h = width, int(round(width / target))
    else:
        new_w, new_h = int(round(height * target)), height
    canvas = Image.new("RGB", (new_w, new_h), (128, 128, 128))
    canvas.paste(image, ((new_w - width) // 2, (new_h - height) // 2))
    return canvas.resize((640, 480))


def draw_hand(frame, hand):
    canvas = frame.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    points = [(p.x * width, p.y * height) for p in hand.landmark]

    for a, b in PALM_LINES:
        draw.line([points[a], points[b]], fill=GRAY, width=5)
    for color, chain in FINGERS:
        for a, b in zip(chain[:-1], chain[1:]):
            draw.line([points[a], points[b]], fill=color, width=5)

    dot_colors = {i: RED for i in PALM_POINTS}
    for color, chain in FINGERS:
        for i in chain[1:]:
            dot_colors[i] = color
    for i, (x, y) in enumerate(points):
        draw.ellipse([x - 7, y - 7, x + 7, y + 7],
                     fill=dot_colors[i], outline=(255, 255, 255), width=2)
    return canvas


def main():
    model = joblib.load(MODEL_PATH)
    model.predict(np.zeros((1, 63)))                       # warm-up

    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

    letters = load_letter_names()
    letter_font, font_path = load_bangla_font(110)
    print(
        f"Letter names loaded: {len(letters)} | Bangla font for the window: {font_path if font_path else 'none found'}")
    if letters and letter_font is None:
        print("No Bangla font found, so the letter is only printed here in the terminal. "
              "Put a Bangla font file at app/bangla_font.ttf to show it in the window too.")

    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        print("Cannot open the camera. On a Mac: System Settings > Privacy & Security > Camera, "
              "then allow Terminal / Visual Studio Code, and run this again.")
        return

    # last predictions, to keep the shown sign steady
    recent = deque(maxlen=7)
    frame_times = deque(maxlen=20)
    mirror_input = False
    last_shown = None
    print("Live demo started. Click the video window, press q or Esc to quit, m to mirror the model input.")

    while True:
        started = time.perf_counter()
        ok, bgr = camera.read()
        if not ok:
            print("The camera gave no picture.")
            break

        frame = to_4x3_frame(Image.fromarray(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        if mirror_input:
            frame = frame.transpose(Image.FLIP_LEFT_RIGHT)

        result = hands.process(np.array(frame))

        sign_number = None
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            values = np.array([[p.x, p.y, p.z]
                              for p in hand.landmark]).reshape(1, -1)
            recent.append(int(model.predict(values)[0]))
            sign_number = Counter(recent).most_common(1)[0][0]
            shown = f"Sign {sign_number}"
            frame = draw_hand(frame, hand)
        else:
            recent.clear()
            shown = "No hand"

        if shown != last_shown:                            # print in the terminal when the sign changes
            if sign_number is not None:
                print(f"Predicted: {letters.get(sign_number, '')}  ({shown})")
            last_shown = shown

        output = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
        if not mirror_input:
            # mirror only the display, like looking in a mirror
            output = cv2.flip(output, 1)

        frame_times.append(time.perf_counter() - started)
        fps = len(frame_times) / sum(frame_times)

        letter = letters.get(
            sign_number, "") if sign_number is not None else ""
        if letter and letter_font is not None:
            output = draw_letter(output, letter, letter_font)
            # "Sign N" goes below the big Bangla letter
            text_y, scale = 165, 1.0
        else:
            text_y, scale = 55, 1.6
        cv2.putText(output, shown, (20, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6)
        cv2.putText(output, shown, (20, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
        cv2.putText(output, f"{fps:.0f} FPS | mirror input: {'ON' if mirror_input else 'OFF'} (m) | quit: q",
                    (20, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Sign2Bangla live", output)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            mirror_input = not mirror_input
            recent.clear()

    camera.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()
