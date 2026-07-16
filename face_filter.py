"""
face_filter.py

Real-time face-landmark detection + a simple expression-triggered filter,
built on MediaPipe's Face Mesh (468 3D landmarks).

Setup:
    conda create -n cvfilter python=3.11 -y
    conda activate cvfilter
    pip install -r requirements.txt

Run from a folder that also has left_eye.png, right_eye.png, fire.png:
    python face_filter.py
Press ESC to quit.
"""

import itertools

import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

LEFT_EYE = mp_face_mesh.FACEMESH_LEFT_EYE
RIGHT_EYE = mp_face_mesh.FACEMESH_RIGHT_EYE
LIPS = mp_face_mesh.FACEMESH_LIPS
FACE_OVAL = mp_face_mesh.FACEMESH_FACE_OVAL

EYE_OPEN_THRESHOLD = 5  # % of face height
MOUTH_OPEN_THRESHOLD = 15  # % of face height


def load_filter(
    path="/home/joox/Desktop/Ai/cv/task/avatars-YC9v9rTiyQhlP4zL-YqrPNA-t1080x1080.jpg",
):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Couldn't find {path} — put it next to this script.")
    return img


def landmark_points(landmarks, connections, w, h):
    """Pixel-space (x, y) points for one face part (e.g. just the left eye),
    pulled out of the full 468-point set using MediaPipe's index groups."""
    idx = set(itertools.chain(*connections))
    return np.array([(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in idx])


def height_ratio(landmarks, part, w, h):
    """How tall a face part is, as a % of the whole face's height.
    This ratio is the signal used to decide open vs. closed — no ML needed,
    just geometry: an open eye/mouth is taller relative to the face than a
    closed one."""
    _, _, _, part_h = cv2.boundingRect(landmark_points(landmarks, part, w, h))
    _, _, _, face_h = cv2.boundingRect(landmark_points(landmarks, FACE_OVAL, w, h))
    return (part_h / face_h) * 100 if face_h else 0


def overlay(frame, filter_img, landmarks, part, w, h, scale=2.5):
    """Paste filter_img onto frame, centered on `part` and sized relative to it.
    filter_img must have a near-black background — that's what gets masked out
    so only the graphic itself shows, with the camera feed visible around it."""
    points = landmark_points(landmarks, part, w, h)
    _, _, _, part_h = cv2.boundingRect(points)
    center = points.mean(axis=0).astype(int)

    target_h = max(int(part_h * scale), 1)
    fh, fw = filter_img.shape[:2]
    target_w = max(int(fw * (target_h / fh)), 1)
    resized = cv2.resize(filter_img, (target_w, target_h))

    x1, y1 = center[0] - target_w // 2, center[1] - target_h // 2
    x2, y2 = x1 + target_w, y1 + target_h
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return frame  # would spill off-frame — skip this frame rather than crash

    mask = cv2.threshold(
        cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), 10, 255, cv2.THRESH_BINARY_INV
    )[1]
    roi = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = cv2.add(cv2.bitwise_and(roi, roi, mask=mask), resized)
    return frame


def main():
    left_eye_img = load_filter("/home/joox/Desktop/Ai/cv/task/left_eye.png)
    right_eye_img = load_filter("/home/joox/Desktop/Ai/cv/task/right_eye.png")
    fire_img = load_filter("/home/joox/Desktop/Ai/cv/task/fire.png")

    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        raise RuntimeError(
            "Couldn't open the webcam — try VideoCapture(1) or check /dev/video*."
        )

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)  # mirror, so it feels like looking in a mirror
        h, w = frame.shape[:2]

        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            landmarks = face_landmarks.landmark

            mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style(),
            )

            if height_ratio(landmarks, LEFT_EYE, w, h) > EYE_OPEN_THRESHOLD:
                frame = overlay(frame, left_eye_img, landmarks, LEFT_EYE, w, h)
            if height_ratio(landmarks, RIGHT_EYE, w, h) > EYE_OPEN_THRESHOLD:
                frame = overlay(frame, right_eye_img, landmarks, RIGHT_EYE, w, h)
            if height_ratio(landmarks, LIPS, w, h) > MOUTH_OPEN_THRESHOLD:
                frame = overlay(frame, fire_img, landmarks, LIPS, w, h, scale=3.5)

        cv2.imshow("Face Filter -- ESC to quit", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
