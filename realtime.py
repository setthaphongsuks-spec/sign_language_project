import time                          # แก้ไข: ย้าย import ออกนอก loop
import cv2
import numpy as np
import mediapipe as mp
from collections import deque
from keras.models import load_model

from config import MODEL_PATH, CONFIDENCE_THRESHOLD, FEATURE_DIM, LABELS_PATH

# MediaPipe API ใหม่
BaseOptions        = mp.tasks.BaseOptions
HandLandmarker     = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode  = mp.tasks.vision.RunningMode

# สีนิ้วแบบ skeleton สีสัน (BGR)
FINGER_COLORS = {
    "thumb":  (0,   165, 255),   # ส้ม
    "index":  (0,   0,   255),   # แดง
    "middle": (0,   255, 255),   # เหลือง
    "ring":   (0,   255, 0),     # เขียว
    "pinky":  (255, 100, 0),     # น้ำเงิน
}

FINGER_GROUPS = {
    "thumb":  [0, 1, 2, 3, 4],
    "index":  [0, 5, 6, 7, 8],
    "middle": [0, 9, 10, 11, 12],
    "ring":   [0, 13, 14, 15, 16],
    "pinky":  [0, 17, 18, 19, 20],
}

PALM_CONNECTIONS = [(0, 1), (1, 5), (5, 9), (9, 13), (13, 17), (17, 0)]
FINGERTIPS = {4: "thumb", 8: "index", 12: "middle", 16: "ring", 20: "pinky"}


def draw_hand_skeleton(image, hand_landmarks, h, w):
    """วาด skeleton มือแบบก้างปลาสีสัน"""
    if hand_landmarks is None or len(hand_landmarks) == 0:
        return

    pts = {i: (int(lm.x * w), int(lm.y * h))
           for i, lm in enumerate(hand_landmarks)}

    # วาด palm (ฝ่ามือ)
    for a, b in PALM_CONNECTIONS:
        cv2.line(image, pts[a], pts[b], (180, 180, 180), 2, cv2.LINE_AA)

    # วาดนิ้วแต่ละสี
    for finger, indices in FINGER_GROUPS.items():
        color = FINGER_COLORS[finger]
        for i in range(len(indices) - 1):
            cv2.line(image, pts[indices[i]], pts[indices[i + 1]], color, 2, cv2.LINE_AA)

    # วาด dots
    for idx, pt in pts.items():
        if idx in FINGERTIPS:
            finger_name = FINGERTIPS[idx]
            cv2.circle(image, pt, 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(image, pt, 5, FINGER_COLORS[finger_name], -1, cv2.LINE_AA)
        elif idx == 0:
            cv2.circle(image, pt, 7, (50, 50, 50), -1, cv2.LINE_AA)
            cv2.circle(image, pt, 5, (200, 200, 200), -1, cv2.LINE_AA)
        else:
            cv2.circle(image, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(image, pt, 3, (80, 80, 80), -1, cv2.LINE_AA)


def normalize_landmarks(vec: np.ndarray) -> np.ndarray:
    """normalize เหมือนตอนเทรน (wrist = origin, scale by max dist)"""
    pts = vec.reshape(21, 3)
    pts = pts - pts[0]
    max_dist = np.linalg.norm(pts, axis=1).max() + 1e-6
    return (pts / max_dist).flatten().astype(np.float32)


def extract_landmarks(hand_landmarks) -> np.ndarray:
    vec = np.array([[lm.x, lm.y, lm.z]
                    for lm in hand_landmarks], dtype=np.float32).flatten()
    return normalize_landmarks(vec)


def draw_ui(image, text_buffer, letter, confidence, h, w):
    # แถบด้านล่าง
    bar_h = 140
    overlay = image.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.88, image, 0.12, 0, image)

    # "Predicted Letter:" label
    cv2.putText(image, "Predicted Letter:",
                (18, h - bar_h + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1, cv2.LINE_AA)

    # ตัวอักษรที่ทำนายขนาดใหญ่
    if letter:
        conf_color = (0, 255, 120) if confidence >= CONFIDENCE_THRESHOLD else (0, 180, 255)
        cv2.putText(image, letter,
                    (18, h - bar_h + 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, conf_color, 4, cv2.LINE_AA)

        # confidence bar
        bar_w = int(confidence * 150)
        cv2.rectangle(image, (130, h - bar_h + 75), (130 + bar_w, h - bar_h + 93),
                      conf_color, -1)
        cv2.putText(image, f"{confidence:.0%}",
                    (290, h - bar_h + 89),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    # Text buffer (แสดง 40 ตัวสุดท้าย) แก้ไข: เพิ่มจาก 30 → 40
    display_text = "Text: " + text_buffer[-40:]
    cv2.putText(image, display_text,
                (18, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # คำแนะนำ มุมบนขวา
    hints = ["Q=Quit", "C=Clear", "SPACE=Add space", "BKSP=Delete"]
    for i, hint in enumerate(hints):
        cv2.putText(image, hint,
                    (w - 180, 25 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 150, 150), 1, cv2.LINE_AA)


def main():
    # ตรวจสอบไฟล์ก่อน
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"ไม่พบ {MODEL_PATH} — กรุณารัน train_model.py ก่อน")
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"ไม่พบ {LABELS_PATH} — กรุณารัน train_model.py ก่อน")

    model  = load_model(str(MODEL_PATH))
    labels = np.load(str(LABELS_PATH), allow_pickle=True)

    # ตรวจสอบ output shape ให้ตรงกับ labels  แก้ไข: เพิ่ม sanity check
    num_model_outputs = model.output_shape[-1]
    if num_model_outputs != len(labels):
        raise ValueError(
            f"Model มี {num_model_outputs} outputs แต่ label_classes มี {len(labels)} — "
            "กรุณา retrain โมเดลใหม่"
        )

    print(f"โหลด model สำเร็จ — {len(labels)} classes: {list(labels)}")

    # Buffer สำหรับ stabilize prediction
    pred_buffer   = deque(maxlen=12)
    confirm_count = 0
    CONFIRM_FRAMES = 20
    last_added    = ""
    text_buffer   = ""
    current_letter = ""
    current_conf   = 0.0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():                      # แก้ไข: ตรวจสอบกล้องก่อน
        raise RuntimeError("ไม่สามารถเปิดกล้องได้ — ตรวจสอบ device index")

    # สร้าง HandLandmarker สำหรับ video
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )

    with HandLandmarker.create_from_options(options) as landmarker:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)   # กระจก
            h, w  = frame.shape[:2]

            # สร้าง MediaPipe Image (convert BGR → RGB)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            # Detect landmarks — timestamp ต้องเพิ่มขึ้นเรื่อยๆ (VIDEO mode)
            timestamp_ms = int(time.time() * 1000)   # import อยู่ข้างบนแล้ว
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            image = frame.copy()

            if result.hand_landmarks:
                hand_lm = result.hand_landmarks[0]

                # วาด skeleton
                draw_hand_skeleton(image, hand_lm, h, w)

                # Predict แก้ไข: ห่อด้วย try/except
                try:
                    vec = extract_landmarks(hand_lm)
                    res = model.predict(vec[np.newaxis], verbose=0)[0]
                    idx  = int(np.argmax(res))
                    conf = float(res[idx])

                    current_letter = labels[idx]
                    current_conf   = conf

                    pred_buffer.append(idx)
                except Exception as e:
                    print(f"[predict error] {e}")
                    current_letter = ""
                    current_conf   = 0.0

                # Auto-type logic
                if len(pred_buffer) >= 8:
                    buf         = list(pred_buffer)
                    most_common = max(set(buf), key=buf.count)
                    stable      = buf.count(most_common) >= 7

                    if stable and labels[most_common] not in ("nothing",):
                        if labels[most_common] == last_added:
                            confirm_count += 1
                        else:
                            confirm_count = 0
                            last_added = labels[most_common]

                        if confirm_count == CONFIRM_FRAMES:
                            letter = labels[most_common]
                            if letter == "space":
                                text_buffer += " "
                            elif letter == "del":
                                text_buffer = text_buffer[:-1]
                            elif letter == "clear":
                                text_buffer = ""
                            else:
                                text_buffer += letter
                            confirm_count = 0   # reset หลังพิมพ์

                # Progress bar (รอ CONFIRM_FRAMES)
                progress = min(confirm_count / CONFIRM_FRAMES, 1.0)
                bar_len  = int(progress * (w - 20))
                cv2.rectangle(image, (10, h - 150), (10 + bar_len, h - 143),
                              (0, 220, 255), -1)

            else:
                current_letter = ""
                current_conf   = 0.0
                pred_buffer.clear()
                confirm_count  = 0
                last_added     = ""

            draw_ui(image, text_buffer, current_letter, current_conf, h, w)

            cv2.imshow("ASL Alphabet — A to Z", image)

            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                text_buffer = ""
                print("Cleared")
            elif key == 8:    # Backspace
                text_buffer = text_buffer[:-1]
            elif key == 32:   # Space bar
                text_buffer += " "

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nข้อความสุดท้าย: {text_buffer}")


if __name__ == "__main__":
    main()