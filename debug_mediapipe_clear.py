import cv2
import mediapipe as mp
from pathlib import Path

path = Path('asl-alphabet/asl_alphabet_train/asl_alphabet_train/clear/clear1.jpg')
img = cv2.imread(str(path))
print('img', path, img is None, getattr(img, 'shape', None), getattr(img, 'dtype', None))
if img is not None:
    img2 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img2)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path='hand_landmarker.task'),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        res = landmarker.detect(mp_image)
        print('result', res)
