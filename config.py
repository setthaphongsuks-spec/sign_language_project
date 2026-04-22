# config.py — ASL Alphabet (A-Z Fingerspelling)

from pathlib import Path

# ── ตัวอักษร ──────────────────────────────────────────────────────────────────
ACTIONS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["space", "del", "nothing"]
NUM_CLASSES = len(ACTIONS)   # 29

# ── Feature: landmark มือ 1 ข้าง = 21 จุด × 3 (x,y,z) = 63 ──────────────────
# ใช้แค่มือขวา (หรือมือเด่น) เพราะ fingerspelling นิ่ง ไม่ต้องการ sequence
FEATURE_DIM = 21 * 3   # 63

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH    = Path("landmark_data")      # .npy ที่ extract จากรูป
MODEL_PATH   = Path("asl_alpha_model.h5")

# ── Training ──────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.85