import threading
import time
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # pointer
    (5, 9), (9, 10), (10, 11), (11, 12),   # Midlefinger
    (9, 13), (13, 14), (14, 15), (15, 16), 
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky & palm
]
FINGERTIP_IDS = {8, 12, 16, 20} # pointer, middlefinger, , pinky

class HandTrackerState:
    """Threadsafety storage for the resulr"""
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_result = None

    def update(self, result, output_image: mp.Image, timestamp_ms: int):
        with self.lock:
            self.latest_result = result

    def get(self):
        with self.lock:
            return self.latest_result


def draw_hands(frame, detection_result):
    if detection_result is None or not detection_result.hand_landmarks:
        return

    h, w, _ = frame.shape

    for hand_landmarks, handedness in zip(
        detection_result.hand_landmarks, detection_result.handedness
    ):
        # Normalizing hand landmarks [0..1] 
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

        # Drawing skeleton lines
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(frame, points[start_idx], points[end_idx], (200, 200, 200), 2, cv2.LINE_AA)

        # Pointin out leafs of fingers graph
        for idx, pt in enumerate(points):
            if idx in FINGERTIP_IDS:
                cv2.circle(frame, pt, 7, (0, 0, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, pt, 4, (0, 255, 0), -1, cv2.LINE_AA)

        # labeling hand
        label = handedness[0].category_name
        cv2.putText(
            frame, label, points[0], cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA
        )


def main():

    state = HandTrackerState()

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=state.update,
    )

    # 0 — index of interated camera.
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("ERROR. Couldn't launch webcamera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1270)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    window_name = "Guitar CV - Step 1"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1920, 1080)

    prev_time = time.perf_counter()
    smooth_fps = 30.0
    with HandLandmarker.create_from_options(options) as landmarker:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Couldn't read a frame from camera.")
                    break

                # flip the image
                frame = cv2.flip(frame, 1)

                # Sending frame to the async interface
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = time.monotonic_ns() // 1_000_000
                landmarker.detect_async(mp_image, timestamp_ms)

                # Drawing hands
                draw_hands(frame, state.get())

                # calculatinfg fps
                curr_time = time.perf_counter()
                dt = curr_time - prev_time
                prev_time = curr_time
                if dt > 0:
                    instant_fps = 1.0 / dt
                    smooth_fps = 0.9 * smooth_fps + 0.1 * instant_fps

                # printing fps
                cv2.putText(
                    frame,
                    f"FPS: {smooth_fps:.1f} | {frame.shape[1]}x{frame.shape[0]}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, frame)

                # Exit with q or Esc
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
