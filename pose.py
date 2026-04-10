import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
import mediapipe.python.solutions.drawing_utils as mp_drawing
import mediapipe.python.solutions.pose as mp_pose
from mediapipe.framework.formats import landmark_pb2

def run_pose_tracking_on_webcam():
    
    cam = cv2.VideoCapture(0)
    cv2.namedWindow("Pose Tracking", cv2.WINDOW_NORMAL)
    fullscreen_set = False

    options = PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="pose_landmarker_lite.task"),
        running_mode=vision.RunningMode.VIDEO,
    )

    with PoseLandmarker.create_from_options(options) as pose_landmarker:
        while cam.isOpened():
            success, frame = cam.read()
            if not success:
                print("Empty frame! Skipping.")
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = pose_landmarker.detect_for_video(mp_image, int(cam.get(cv2.CAP_PROP_POS_MSEC)))

            if results.pose_landmarks:
                for pose_landmarks in results.pose_landmarks:
                    pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
                    pose_landmarks_proto.landmark.extend([
                        landmark_pb2.NormalizedLandmark(
                            x=lm.x, y=lm.y, z=lm.z,
                            visibility=lm.visibility, presence=lm.presence
                        ) for lm in pose_landmarks
                    ])
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=pose_landmarks_proto,
                        connections=mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                        connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                    )

            cv2.imshow("Pose Tracking", cv2.flip(frame, 1))
            if not fullscreen_set:
                cv2.setWindowProperty("Pose Tracking", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                fullscreen_set = True
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cam.release()

if __name__ == "__main__":
    run_pose_tracking_on_webcam()