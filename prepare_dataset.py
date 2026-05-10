import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm

from config import ACTIONS, DATA_PATH, FEATURE_DIM

ASL_DATA_PATH = Path("asl-alphabet/asl_alphabet_train/asl_alphabet_train")   # ← nested folder

# MediaPipe API ใหม่
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def image_to_landmark(img_path: Path, landmarker) -> np.ndarray | None:
    """
    อ่านรูป → detect มือ → คืน landmark vector ขนาด 63 (21×3)
    คืน None ถ้า detect ไม่เจอมือ
    """
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    # แปลงเป็น RGB ก่อนส่งให้ MediaPipe
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    # Detect landmarks
    result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        return None

    # ใช้มือแรกที่เจอ
    lm = result.hand_landmarks[0]
    vec = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32).flatten()
    assert vec.shape == (FEATURE_DIM,)
    return vec


def main():
    if not ASL_DATA_PATH.exists():
        raise FileNotFoundError(
            f"ไม่พบ {ASL_DATA_PATH}\n"
            "กรุณาโหลด dataset จาก:\n"
            "  https://www.kaggle.com/datasets/grassknoted/asl-alphabet\n"
            "แล้ว unzip ไว้ใน asl-alphabet/"
        )

    DATA_PATH.mkdir(parents=True, exist_ok=True)

    stats = {"ok": 0, "skip": 0, "no_hand": 0}

    # สร้าง HandLandmarker options
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    with HandLandmarker.create_from_options(options) as landmarker:

        for label in ACTIONS:
            label_dir = ASL_DATA_PATH / label
            if not label_dir.exists():
                print(f"ไม่พบโฟลเดอร์: {label_dir}")
                continue

            out_dir = DATA_PATH / label
            out_dir.mkdir(exist_ok=True)

            img_files = sorted(label_dir.glob("*.jpg")) + sorted(label_dir.glob("*.JPG"))
            print(f"[{label:>7}] {len(img_files)} รูป", end=" → ")

            ok_count = 0
            for img_path in tqdm(img_files, desc=label, leave=False):
                out_path = out_dir / f"{img_path.stem}.npy"
                if out_path.exists():
                    stats["skip"] += 1
                    ok_count += 1
                    continue

                vec = image_to_landmark(img_path, landmarker)
                if vec is None:
                    stats["no_hand"] += 1
                    continue

                np.save(str(out_path), vec)
                stats["ok"] += 1
                ok_count += 1

            print(f"บันทึกแล้ว {ok_count} vectors")

    print(f"\n เสร็จสิ้น!")
    print(f"   บันทึกใหม่     : {stats['ok']}")
    print(f"   ข้าม (มีแล้ว)  : {stats['skip']}")
    print(f"   detect ไม่ได้  : {stats['no_hand']}")
    print(f"\nขั้นตอนถัดไป → python train_model.py")


if __name__ == "__main__":
    main()