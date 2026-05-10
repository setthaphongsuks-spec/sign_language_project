# ASL Alphabet (A-Z Fingerspelling)

from pathlib import Path

# ตัวอักษร A-Z + special tokens
ACTIONS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space", "del", "nothing", "clear"]
NUM_CLASSES = len(ACTIONS)   # 30

# Feature: landmark มือ 1 ข้าง = 21 จุด × 3 (x,y,z) = 63
FEATURE_DIM = 21 * 3   # 63

# Paths
DATA_PATH    = Path("landmark_data")
MODEL_PATH   = Path("asl_alpha_model.h5")
LABELS_PATH  = Path("label_classes.npy")   # เพิ่ม: path เดียวกันทุกไฟล์

# Training
CONFIDENCE_THRESHOLD = 0.85