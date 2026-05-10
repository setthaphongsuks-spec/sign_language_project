import os
import random
from pathlib import Path
from PIL import Image

# รับ path จาก argument หรือ input() แทน
import sys

def get_source_path() -> Path:
    if len(sys.argv) >= 2:
        p = Path(sys.argv[1])
    else:
        raw = input("ระบุ path รูปต้นแบบ (png/jpg): ").strip().strip('"').strip("'")
        p = Path(raw)

    if not p.exists():
        print(f"ไม่พบไฟล์: {p}")
        sys.exit(1)
    return p


def augment_image(original: Image.Image, width: int, height: int) -> Image.Image:
    """Augment เล็กน้อย: หมุนเล็กน้อย + crop ขอบ"""
    angle   = random.uniform(-1, 1)
    rotated = original.rotate(angle, resample=Image.BICUBIC, expand=False)

    crop_px = 5
    cropped = rotated.crop((crop_px, crop_px, width - crop_px, height - crop_px))

    return cropped.resize((width, height), resample=Image.BICUBIC)


def main():
    file_path = get_source_path()
    original  = Image.open(file_path).convert("RGB")
    width, height = original.size

    # ← แก้ไข: บันทึกไปตรงๆ ที่ dataset/clear/ เพื่อ prepare_dataset.py จะหาเจอ
    output_folder = Path(
        "asl-alphabet/asl_alphabet_train/asl_alphabet_train/clear"
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    NUM_IMAGES = 3000
    print(f"สร้าง {NUM_IMAGES} รูป → {output_folder}")

    for i in range(NUM_IMAGES):
        img       = augment_image(original, width, height)
        save_path = output_folder / f"clear{i + 1}.jpg"
        img.save(str(save_path), quality=95)   # ← แก้ไข: 95 แทน 100 (เร็วกว่า, ขนาดเล็กกว่า)

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{NUM_IMAGES}")

    print(f"\nเสร็จแล้ว — {NUM_IMAGES} รูปใน {output_folder}")
    print("ขั้นตอนถัดไป → python prepare_dataset.py")


if __name__ == "__main__":
    main()