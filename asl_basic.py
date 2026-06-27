import cv2
import mediapipe as mp
import time
import os

# 1. Setup MediaPipe Tasks - Using your existing .task file
model_path = 'hand_landmarker.task'
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1)

# 2. Initialize Variables
cap = cv2.VideoCapture(0)
current_sentence = ""
last_letter = ""
letter_start_time = 0
CONFIRM_TIME = 1.0  # Hold a sign for 1 second to type it

print("ASL Speller Started!")
print("Commands: 'q' to Quit, 'c' to Clear, 's' to Save to File")

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Convert frame for MediaPipe
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        results = landmarker.detect(mp_image)

        detected_letter = "None"

        if results.hand_landmarks:
            for hl in results.hand_landmarks:
                # Finger tip vs knuckle logic (8=Index, 12=Middle, 16=Ring, 20=Pinky)
                up = [hl[8].y < hl[6].y, hl[12].y < hl[10].y, hl[16].y < hl[14].y, hl[20].y < hl[18].y]
                
                # --- ASL MATH DICTIONARY ---
                if up == [False, False, False, False]:
                    if hl[4].y < hl[8].y: detected_letter = "A"
                    else: detected_letter = "S"
                elif up == [True, True, True, True]:   detected_letter = "B" # Also Space
                elif up == [True, False, False, False]: detected_letter = "D"
                elif up == [True, True, False, False]:  detected_letter = "V"
                elif up == [True, True, True, False]:  detected_letter = "W"
                elif up == [False, False, False, True]: detected_letter = "I" # Also Backspace
                elif up == [True, False, False, True]:  detected_letter = "Y"
                elif hl[4].x < hl[3].x and up[0]:       detected_letter = "L"

                # --- TYPING LOGIC ---
                if detected_letter == last_letter and detected_letter != "None":
                    if time.time() - letter_start_time > CONFIRM_TIME:
                        if detected_letter == "B": 
                            current_sentence += " "
                            os.system("say 'space' &")
                        elif detected_letter == "I": 
                            current_sentence = current_sentence[:-1]
                            os.system("say 'back' &")
                        else:
                            current_sentence += detected_letter
                            os.system(f"say {detected_letter} &")
                        
                        letter_start_time = time.time() # Reset timer
                else:
                    last_letter = detected_letter
                    letter_start_time = time.time()

        # --- UI DESIGN (Must be aligned with the while loop) ---
        # Blue Header Bar
        cv2.rectangle(frame, (0, 0), (w, 60), (255, 0, 0), -1)
        cv2.putText(frame, f"Current Sign: {detected_letter}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Dark Bottom Bar for Sentence
        cv2.rectangle(frame, (0, h-70), (w, h), (30, 30, 30), -1)
        cv2.putText(frame, f"Sentence: {current_sentence}", (20, h-25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('ASL Air Speller Pro', frame)
        
        # --- KEYBOARD COMMANDS ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        if key == ord('c'): current_sentence = ""
        if key == ord('s'):
            with open("sentences.txt", "a") as f:
                f.write(current_sentence + "\n")
            os.system("say 'Sentence saved to file' &")

cap.release()
cv2.destroyAllWindows()
