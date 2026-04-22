# train_model.py
# เทรน MLP classifier จาก landmark 63 features → 29 class (A-Z + space/del/nothing)
#
# ทำไมใช้ MLP ไม่ใช้ CNN?
#   - Input คือ landmark coordinates (63 ตัวเลข) ไม่ใช่รูปภาพ
#   - MLP เร็วกว่า เล็กกว่า แม่นยำพอสำหรับ static gesture
#   - inference < 1ms บน CPU

import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.utils import to_categorical

from config import ACTIONS, DATA_PATH, MODEL_PATH, FEATURE_DIM, NUM_CLASSES


def load_data():
    X, y = [], []

    for label in ACTIONS:
        label_dir = DATA_PATH / label
        if not label_dir.exists():
            print(f"  ⚠️  ไม่พบ {label_dir} — ข้าม")
            continue

        files = sorted(label_dir.glob("*.npy"))
        if not files:
            print(f"  ⚠️  {label}: ไม่มีไฟล์ .npy")
            continue

        for f in files:
            vec = np.load(str(f))
            if vec.shape == (FEATURE_DIM,):
                X.append(vec)
                y.append(label)

        print(f"  [{label:>7}] {len(files)} samples")

    return np.array(X, dtype=np.float32), np.array(y)


def normalize_landmarks(X: np.ndarray) -> np.ndarray:
    """
    Normalize ให้ wrist (landmark 0) เป็น origin
    แล้ว scale ด้วย max distance → ทำให้ไม่ขึ้นกับระยะกล้อง
    """
    X = X.reshape(-1, 21, 3)
    wrist = X[:, 0:1, :]          # (N, 1, 3)
    X = X - wrist                  # translate ให้ wrist = 0

    # scale ด้วย max distance จาก wrist
    dist = np.linalg.norm(X, axis=2)          # (N, 21)
    max_dist = dist.max(axis=1, keepdims=True) + 1e-6   # (N, 1)
    X = X / max_dist[:, :, np.newaxis]

    return X.reshape(-1, FEATURE_DIM)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("ไม่พบ landmark_data/ — กรุณารัน prepare_dataset.py ก่อน")

    print("โหลด data...")
    X, y_str = load_data()

    if len(X) == 0:
        raise ValueError("ไม่มีข้อมูลเลย — ตรวจสอบ landmark_data/")

    print(f"\nรวม {len(X)} samples, {len(set(y_str))} classes")

    # Normalize
    X = normalize_landmarks(X)

    # Encode labels
    le = LabelEncoder()
    le.fit(ACTIONS)
    y = to_categorical(le.transform(y_str), NUM_CLASSES)

    # บันทึก label encoder order
    np.save("label_classes.npy", le.classes_)
    print(f"บันทึก label_classes.npy")

    # Train/Val split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y_str
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)}\n")

    # ── Model: MLP ──────────────────────────────────────────────────────────
    model = Sequential([
        Dense(256, activation="relu", input_shape=(FEATURE_DIM,)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),

        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.2),

        Dense(64, activation="relu"),
        Dense(NUM_CLASSES, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["categorical_accuracy"],
    )
    model.summary()

    # ── Callbacks ────────────────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(
            str(MODEL_PATH),
            monitor="val_categorical_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_categorical_accuracy",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            verbose=1,
        ),
    ]

    model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=64,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
    )

    print(f"\n✅ บันทึก model แล้ว: {MODEL_PATH}")
    print(f"ขั้นตอนถัดไป → python realtime.py")


if __name__ == "__main__":
    main()