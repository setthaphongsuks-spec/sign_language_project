# test_mediapipe.py — ทดสอบว่า MediaPipe ทำงานได้ก่อนเริ่ม pipeline
import cv2
import mediapipe as mp

mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5,
                           min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        mp_drawing.draw_landmarks(image, results.left_hand_landmarks,  mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.pose_landmarks,       mp_holistic.POSE_CONNECTIONS)

        lh = len(results.left_hand_landmarks.landmark)  if results.left_hand_landmarks  else 0
        rh = len(results.right_hand_landmarks.landmark) if results.right_hand_landmarks else 0
        cv2.putText(image, f"Left: {lh} pts  Right: {rh} pts",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("MediaPipe Test — กด Q เพื่อปิด", image)
        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
print("เสร็จแล้ว!")