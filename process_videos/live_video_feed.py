import argparse
import pathlib

import cv2
import mediapipe as mp

from helpers.pose_landmarker import LANDMARK_NAMES, create_pose_landmarker

# This script uses mediapipe to parse videos to extract coordinates of
# the user's joints. You find documentation about mediapipe here:
#  https://github.com/google-ai-edge/mediapipe/

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_VIDEO = SCRIPT_DIR.parent / "demo_data" / "demo_video_rotate.mp4"


def parse_arguments():
    parser = argparse.ArgumentParser(description="Show MediaPipe pose data from a video or webcam.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input-video", type=pathlib.Path, default=DEFAULT_VIDEO)
    source.add_argument("--camera", type=int, help="Webcam index, usually 0.")
    parser.add_argument("--flip-image", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--hide-data", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # open the webcam (e.g. --camera 0) or the video file
    if args.camera is not None:
        capture = cv2.VideoCapture(args.camera)
    else:
        capture = cv2.VideoCapture(str(args.input_video))
    if not capture.isOpened():
        raise FileNotFoundError("Could not open the video or webcam.")
    landmarker = create_pose_landmarker()

    timestamp = -1

    while True:
        # 1. read the next frame from the video or webcam
        success, image = capture.read()
        if not success:
            break  # end of the video
        if args.flip_image:
            image = cv2.flip(image, 1)

        # 2. MediaPipe needs an RGB image (OpenCV uses BGR) and a timestamp in
        #    milliseconds that increases with every frame
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        timestamp = max(int(round(capture.get(cv2.CAP_PROP_POS_MSEC))), timestamp + 1)

        # 3. ask MediaPipe for the pose in this frame
        result = landmarker.detect_for_video(mp_image, timestamp)
        # pose_landmarks contains one list of 33 landmarks per detected person
        landmarks = result.pose_landmarks[0] if result.pose_landmarks else None

        # 4. use the landmarks - here we just print some of them
        if landmarks is not None and not args.hide_data:
            output = f"timestamp: {timestamp / 1000:.1f} seconds\n"
            for joint_name in ["nose", "right_wrist", "left_wrist"]:
                joint_data = landmarks[LANDMARK_NAMES.index(joint_name)]
                output += (
                    f"   {joint_name:<12s} > (x: {joint_data.x:.2f}, "
                    f"y: {joint_data.y:.2f}, z: {joint_data.z:.2f}) "
                    f"[{joint_data.visibility * 100:3.0f}% visible]\n"
                )
            print(output)

        # 5. draw the pose onto the image and show it
        if not args.no_preview:
            if landmarks is not None:
                mp.tasks.vision.drawing_utils.draw_landmarks(
                    image,
                    landmarks,
                    mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS,
                    landmark_drawing_spec=mp.tasks.vision.drawing_styles.get_default_pose_landmarks_style(),
                )
            cv2.imshow("MediaPipe Pose", image)
            if cv2.waitKey(5) & 0xFF == 27:  # ESC quits
                break

    capture.release()
    landmarker.close()
    cv2.destroyAllWindows()
