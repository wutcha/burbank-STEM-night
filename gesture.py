import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import GestureRecognizer, GestureRecognizerOptions
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.hands as mp_hands
import mediapipe.python.solutions.drawing_styles as mp_drawing_styles
from mediapipe.framework.formats import landmark_pb2

def run_gesture_recognition_on_webcam():
    
    cam = cv2.VideoCapture(0)
    cv2.namedWindow("Gesture Recognition", cv2.WINDOW_NORMAL)
    fullscreen_set = False

    options = GestureRecognizerOptions(
        base_options=python.BaseOptions(model_asset_path="gesture_recognizer.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    with GestureRecognizer.create_from_options(options) as gesture_recognizer:
        while cam.isOpened():
            success, frame = cam.read()
            if not success:
                print("Empty frame! Skipping.")
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = gesture_recognizer.recognize_for_video(mp_image, int(cam.get(cv2.CAP_PROP_POS_MSEC)))

            
            # if results.gestures:
            #     for gesture_list in results.gestures:
            #         for gesture in gesture_list:
            #             print(f"Gesture: {gesture.category_name} (score: {gesture.score:.2f})")
            
            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
                    hand_landmarks_proto.landmark.extend([
                        landmark_pb2.NormalizedLandmark(
                            x=lm.x, y=lm.y, z=lm.z,
                            visibility=lm.visibility, presence=lm.presence
                        ) for lm in hand_landmarks
                    ])
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=hand_landmarks_proto,
                        connections=mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
                        connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style(),
                    )

            frame = cv2.flip(frame,1)
            cv2.putText(frame, f"Sign: {results.gestures[0][0].category_name if results.gestures else 'None'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            cv2.imshow("Gesture Recognition", frame)
            if not fullscreen_set:
                cv2.setWindowProperty("Gesture Recognition", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                fullscreen_set = True
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cam.release()

if __name__ == "__main__":
    run_gesture_recognition_on_webcam()