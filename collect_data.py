import cv2
import mediapipe as mp
import csv
import numpy as np

# 1. Setup MediaPipe Tasks
model_path = 'hand_landmarker.task'
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1)

cap = cv2.VideoCapture(0)
print("COLLECTOR: Hold a sign and tap that letter on your keyboard.")
print("Tap 'q' to quit.")

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, image = cap.read()
        if not success: break
        image = cv2.flip(image, 1)
        
        # Convert to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        results = landmarker.detect(mp_image)
        
        if results.hand_landmarks:
            for hl in results.hand_landmarks:
                # Draw landmarks manually for feedback
                for lm in hl:
                    x, y = int(lm.x * image.shape[1]), int(lm.y * image.shape[0])
                    cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

                # Wait for key press to save data
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'): break
                elif key != 255:
                    # Save Label + 21 coordinates (x, y, z)
                    row = [chr(key)]
                    for lm in hl:
                        row.extend([lm.x, lm.y, lm.z])
                    
                    with open('hand_data.csv', 'a', newline='') as f:
                        csv.writer(f).writerow(row)
                    print(f"Saved: {chr(key)}")

        cv2.imshow('Modern Data Collector', image)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
