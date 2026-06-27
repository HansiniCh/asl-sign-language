import cv2
import time

# On Mac, sometimes we need to tell OpenCV exactly which 'backend' to use
def test_camera():
    # Try indices 0 through 2
    for index in range(3):
        print(f"Testing Camera Index: {index}...")
        cap = cv2.VideoCapture(index)
        
        # Give the camera a second to warm up
        time.sleep(1) 
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"SUCCESS! Camera found at index {index}")
                while True:
                    ret, frame = cap.read()
                    # Force the window to stay on top
                    cv2.imshow('Camera Test', frame)
                    cv2.setWindowProperty('Camera Test', cv2.WND_PROP_TOPMOST, 1)
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                cap.release()
                cv2.destroyAllWindows()
                return
            else:
                print(f"Index {index} opened but failed to grab a frame.")
        else:
            print(f"Index {index} could not be opened.")
        cap.release()

    print("No working camera found. Check if another app (Zoom/FaceTime) is open!")

test_camera()
