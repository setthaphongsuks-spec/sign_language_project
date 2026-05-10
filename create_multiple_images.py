import os
import random
from PIL import Image
from tkinter import Tk, filedialog

# เลือกรูปต้นแบบ
root = Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="เลือกรูปต้นแบบ",
    filetypes=[("Image Files", "*.png *.jpg *.jpeg")]
)

if not file_path:
    print("ไม่ได้เลือกรูป")
    exit()

# โหลดรูปต้นฉบับ
original = Image.open(file_path).convert("RGB")

# สร้างโฟลเดอร์
output_folder = "generated_images"
os.makedirs(output_folder, exist_ok=True)

width, height = original.size

# สร้าง 3000 รูป
# ไม่มีขอบเขียว
for i in range(3000):

    img = original.copy()

    # หมุนน้อยมาก
    angle = random.uniform(-1, 1)

    rotated = img.rotate(
        angle,
        resample=Image.BICUBIC,
        expand=False
    )

    # Crop ขอบออกนิดหน่อย
    crop_pixels = 5

    cropped = rotated.crop((
        crop_pixels,
        crop_pixels,
        width - crop_pixels,
        height - crop_pixels
    ))

    # Resize กลับขนาดเดิม
    final_img = cropped.resize((width, height))

    # บันทึก
    save_path = os.path.join(
        output_folder,
        f"clear{i+1}.jpg"
    )

    final_img.save(save_path, quality=100)

    print(f"สร้างรูป {i+1}/3000")

print("เสร็จแล้ว")