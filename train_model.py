import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns

from config import ACTIONS, DATA_PATH, MODEL_PATH, FEATURE_DIM, NUM_CLASSES


def load_data():
    X, y = [], []

    for label in ACTIONS:
        label_dir = DATA_PATH / label
        if not label_dir.exists():
            print(f"ไม่พบ {label_dir} — ข้าม")
            continue

        files = sorted(label_dir.glob("*.npy"))
        if not files:
            print(f"{label}: ไม่มีไฟล์ .npy")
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
    y_int = le.transform(y_str)
    y = to_categorical(y_int, NUM_CLASSES)

    # บันทึก label encoder order
    np.save("label_classes.npy", le.classes_)
    print(f"บันทึก label_classes.npy")

    # ตรวจสอบจำนวนตัวอย่างต่อคลาส
    unique_labels, counts = np.unique(y_str, return_counts=True)
    class_counts = dict(zip(unique_labels, counts))
    missing = sorted(set(ACTIONS) - set(unique_labels))
    if missing:
        print(f"คลาสที่ไม่มี data: {missing}")

    too_few = [label for label, count in class_counts.items() if count < 2]
    if too_few:
        print(f"คลาสที่มีตัวอย่างน้อยกว่า 2: {too_few}")
        print("จะข้ามคลาสเหล่านี้ก่อน train เพื่อให้ stratify ทำงานได้")
        keep_mask = np.isin(y_str, [label for label in unique_labels if class_counts[label] >= 2])
        X = X[keep_mask]
        y_str = y_str[keep_mask]
        y_int = y_int[keep_mask]
        y = to_categorical(y_int, NUM_CLASSES)

    # Train/Val split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y_str
    )
    print(f"Train: {len(X_train)} | Val: {len(X_val)}\n")

    #Model: MLP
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

    #Callbacks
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

    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=64,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
    )

    print(f"\nบันทึก model แล้ว: {MODEL_PATH}")

    # ประเมินโมเดลบน validation set
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nValidation Accuracy: {val_acc:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")

    # ทำนายบน validation set
    y_val_pred = model.predict(X_val, verbose=0)
    y_val_pred_classes = np.argmax(y_val_pred, axis=1)
    y_val_true_classes = np.argmax(y_val, axis=1)

    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT (Validation Set)")
    print("="*60)
    present_classes = sorted(set(y_val_true_classes) | set(y_val_pred_classes))
    report = classification_report(y_val_true_classes, y_val_pred_classes,
                                labels=present_classes,
                                target_names=[le.classes_[i] for i in present_classes],
                                digits=4)
    print(report)

    # วาดกราฟ Accuracy และ Loss
    if history:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Accuracy plot
        axes[0].plot(history.history['categorical_accuracy'], label='Train Accuracy', linewidth=2)
        axes[0].plot(history.history['val_categorical_accuracy'], label='Val Accuracy', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Loss plot
        axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
        axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].set_title('Model Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=100)
        print("\nบันทึกกราฟ → training_history.png")
        plt.close()

    # วาด Confusion Matrix
    cm = confusion_matrix(y_val_true_classes, y_val_pred_classes)
    plt.figure(figsize=(12, 10))
    present_labels = [le.classes_[i] for i in present_classes]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=present_labels, yticklabels=present_labels)
    plt.title('Confusion Matrix (Validation Set)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=100)
    print("บันทึกกราฟ → confusion_matrix.png")
    plt.close()

    print(f"\nขั้นตอนถัดไป → python realtime.py")


if __name__ == "__main__":
    main()