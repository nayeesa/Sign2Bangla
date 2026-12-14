"""
app.py - Sign2Bangla demo (Streamlit)

Takes a hand photo (upload, camera, or a random test image), finds the hand with MediaPipe,
and predicts the sign with the final landmark SVM (models/svm_final.joblib).

Run from ~/Sign2Bangla:
    streamlit run app/app.py
"""

import base64
import io
import sys
import time
from pathlib import Path

import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT_DIR = Path(__file__).resolve().parent.parent

# The saved SVM model needs landmark_features when it is loaded.
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "src"))
import landmark_features  # noqa: F401

MODEL_PATH = PROJECT_DIR / "models" / "svm_final.joblib"
MANIFEST_PATH = PROJECT_DIR / "dataset" / "processed" / "alphabet_manifest_split.csv"
NAMES_PATH = PROJECT_DIR / "app" / "class_names.csv"

st.set_page_config(page_title="Sign2Bangla demo", layout="wide")


# ---------------------------------------------------------------
# Loading (done once, then cached)
# ---------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    # warm-up call (the very first prediction is slower)
    model.predict(np.zeros((1, 63)))
    return model


@st.cache_resource
def load_hand_detector():
    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    hands.process(np.zeros((480, 640, 3), dtype=np.uint8))     # warm-up call
    return hands


@st.cache_data
def load_manifest():
    if not MANIFEST_PATH.exists():
        return pd.DataFrame(columns=["image_path", "signer_id", "label", "split"])

    return pd.read_csv(
        MANIFEST_PATH,
        usecols=["image_path", "signer_id", "label", "split"]
    )


def reference_photos(label, count=3):
    # Reference photos are optional; prediction does not depend on them.
    rows = load_manifest()

    if rows.empty:
        return []

    rows = rows[(rows["split"] == "train") & (rows["label"] == int(label))]
    one_per_signer = rows.groupby("signer_id").head(1)

    if one_per_signer.empty:
        return []

    picks = one_per_signer.sample(
        n=min(count, len(one_per_signer)), random_state=0
    )

    photos = []
    for path in picks["image_path"]:
        image_path = Path(path)
        if image_path.exists():
            try:
                photos.append(Image.open(image_path).convert("RGB"))
            except Exception:
                continue

    return photos


def show_image(container, image, caption=""):
    # Put the picture directly into the page (more reliable than Streamlit's own image files)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    container.markdown(
        f'<img src="data:image/jpeg;base64,{data}" style="width:100%; border-radius:6px;">'
        f'<p style="color:gray; font-size:0.85rem; margin-top:4px;">{caption}</p>',
        unsafe_allow_html=True,
    )


def show_reference_row(container, label, title):
    photos = reference_photos(label)

    if not photos:
        return

    container.markdown(title)
    columns = container.columns(3)

    for column, photo in zip(columns, photos):
        show_image(column, photo.resize((320, 240)))


@st.cache_data
def load_class_names():
    if NAMES_PATH.exists():
        table = pd.read_csv(NAMES_PATH)
        return {int(label): str(name) for label, name in zip(table["label"], table["name"])}
    return {}


def sign_name(label):
    return load_class_names().get(int(label), f"Sign {int(label)}")


def ask_true_sign():
    # Optional: the user says which sign they are showing, so the app can tell right from wrong
    options = ["(not set)"] + [sign_name(i) for i in range(37)]
    choice = st.selectbox("Which sign are you showing? (optional: then the app tells you if it is right or wrong)",
                          options)
    return None if choice == "(not set)" else options.index(choice) - 1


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


# Colours and finger groups (same idea as the MediaPipe hand pictures: palm red/gray, one colour per finger)
GRAY, RED = (128, 128, 128), (255, 48, 48)
PEACH, PURPLE, YELLOW, GREEN, BLUE = (
    255, 229, 180), (128, 64, 128), (255, 204, 0), (48, 255, 48), (21, 101, 192)

PALM_LINES = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
FINGERS = [                      # (colour, landmark numbers from the base to the tip)
    (PEACH, [1, 2, 3, 4]),       # thumb
    (PURPLE, [5, 6, 7, 8]),      # index finger
    (YELLOW, [9, 10, 11, 12]),   # middle finger
    (GREEN, [13, 14, 15, 16]),   # ring finger
    (BLUE, [17, 18, 19, 20]),    # little finger
]
PALM_POINTS = [0, 1, 5, 9, 13, 17]


def draw_hand(frame, hand, show_numbers=False):
    # Draw the 21 landmarks on a copy of the picture: thick coloured lines and big dots with a white edge.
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

    try:
        font = ImageFont.load_default(size=16)
    except TypeError:
        font = ImageFont.load_default()

    radius = 7
    for i, (x, y) in enumerate(points):
        draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                     fill=dot_colors[i], outline=(255, 255, 255), width=2)
        if show_numbers:
            draw.text((x + 9, y - 9), str(i), fill=(255, 255, 255), font=font,
                      stroke_width=2, stroke_fill=(0, 0, 0))
    return canvas


model = load_model()
hands = load_hand_detector()

# ---------------------------------------------------------------
# Page
# ---------------------------------------------------------------
st.title("Sign2Bangla: Bangla sign recognition demo")
st.caption(
    "MediaPipe finds the hand landmarks, then an SVM predicts the sign (37 classes).")

with st.sidebar:
    st.header("About this demo")
    st.write(
        "Method: MediaPipe hand landmarks + SVM, trained on 8 signers of the BdSL47 dataset.")
    st.write("On a signer the model never saw, accuracy was **75.1%** (test signer User 09), "
             "but only about **62%** on average across signers.")
    st.write("It can fail when the hand is held very differently from the training photos "
             "(very close, rotated, partly hidden).")
    st.write("Some signs stand for several letters (for example Sign 33 = শ/ষ/স), as in the dataset paper.")
    show_numbers = st.checkbox("Show landmark numbers (0 to 20)", value=False)
    mirror = st.checkbox(
        "Mirror the photo (try this if you sign with the other hand)", value=False)

manifest_available = MANIFEST_PATH.exists()

image_sources = ["Upload a photo", "Use the camera"]

if manifest_available:
    image_sources.append("Random test image (User 09)")

source = st.radio(
    "Image source",
    image_sources,
    horizontal=True,
)

image, true_label = None, None

if source == "Upload a photo":
    true_label = ask_true_sign()
    uploaded = st.file_uploader(
        "Choose a photo of one hand", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image = Image.open(uploaded)
elif source == "Use the camera":
    true_label = ask_true_sign()
    shot = st.camera_input("Take a photo of one hand")
    if shot is not None:
        image = Image.open(shot)
else:
    test_rows = load_manifest()
    test_rows = test_rows[test_rows["split"] == "test"]
    if st.button("Pick another random test image") or "sample" not in st.session_state:
        row = test_rows.sample(1).iloc[0]
        st.session_state["sample"] = (row["image_path"], int(row["label"]))
    path, true_label = st.session_state["sample"]
    image = Image.open(path)

if image is None:
    st.info("Choose an image to start.")
    st.stop()

# ---------------------------------------------------------------
# Find the hand
# ---------------------------------------------------------------
frame = to_4x3_frame(ImageOps.exif_transpose(image).convert("RGB"))
if mirror:
    frame = ImageOps.mirror(frame)
array = np.array(frame)

start = time.perf_counter()
result = hands.process(array)
extract_ms = (time.perf_counter() - start) * 1000

left, right = st.columns(2)

if result.multi_hand_landmarks is None:
    show_image(left, frame, "Input (resized to 640 x 480)")
    right.warning(
        "No hand was detected. Try a clearer photo: one hand, good light, hand fully in the picture.")
    st.stop()

hand = result.multi_hand_landmarks[0]
show_image(left, draw_hand(frame, hand, show_numbers),
           "Detected hand landmarks (21 points)")

# ---------------------------------------------------------------
# Predict
# ---------------------------------------------------------------
values = np.array([[p.x, p.y, p.z] for p in hand.landmark]).reshape(
    1, -1)   # x00, y00, z00, ... x20, y20, z20

start = time.perf_counter()
predicted = int(model.predict(values)[0])
svm_ms = (time.perf_counter() - start) * 1000

scores = model.decision_function(values)[0]

right.subheader("Predicted sign")
right.markdown(f"# {sign_name(predicted)}")

if true_label is not None:
    if predicted == true_label:
        right.success(f"Correct. The sign is {sign_name(true_label)}")
    else:
        right.error(
            f"Wrong. Expected {sign_name(true_label)}, but the model predicted {sign_name(predicted)}.")
        show_reference_row(
            right, true_label, "**Reference photos of the expected sign** (training signers)")

show_reference_row(right, predicted,
                   "**Reference photos of the predicted sign** (training signers). "
                   "Same hand shape and same hand as yours? Then the prediction is probably right.")

top = np.argsort(scores)[::-1][:5]
chart = pd.DataFrame(
    {"model score": scores[top]},
    index=[sign_name(model.classes_[i]) for i in top],
)
right.caption("Top 5 signs by model score (a ranking, not a probability)")
right.bar_chart(chart)

col1, col2, col3 = right.columns(3)
col1.metric("MediaPipe extraction", f"{extract_ms:.0f} ms")
col2.metric("SVM prediction", f"{svm_ms:.1f} ms")
col3.metric("Total", f"{extract_ms + svm_ms:.0f} ms")
right.caption(
    "Times are measured on this computer for this image and vary from run to run.")
