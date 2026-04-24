
import cv2
import threading
import os
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

VIDEO_PATH = 'kucing.mp4'

def play_video(path):
    cap = cv2.VideoCapture(path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow('Kucing', frame)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyWindow('Kucing')

def detect_hand_sign():
    cap = cv2.VideoCapture(0)
    video_playing = False
    video_thread = None

    # Path model hand landmark mediapipe
    model_path = mp_python.VisionRunningMode.IMAGE
    base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=None
    )
    detector = vision.HandLandmarker.create_from_options(options)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            mp_image = mp_python.vision.Image(image_format=mp_python.vision.ImageFormat.SRGB, data=frame)
            result = detector.detect(mp_image)
            hand_detected = len(result.hand_landmarks) > 0
            # Visualisasi (opsional, hanya bounding box)
            if hand_detected:
                for landmarks in result.hand_landmarks:
                    for lm in landmarks:
                        x, y = int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])
                        cv2.circle(frame, (x, y), 5, (0,255,0), -1)
            cv2.imshow('Webcam', frame)
            if hand_detected and not video_playing:
                video_playing = True
                video_thread = threading.Thread(target=play_video, args=(VIDEO_PATH,))
                video_thread.start()
            if not hand_detected:
                video_playing = False
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if video_thread and video_thread.is_alive():
            video_thread.join()

if __name__ == '__main__':
    detect_hand_sign()
    detect_hand_sign()
