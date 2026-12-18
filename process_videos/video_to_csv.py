import argparse
from pathlib import Path
import time

import cv2
import mediapipe as mp
import pandas as pd

from helpers.pose_landmarker import COLUMN_NAMES, LANDMARK_VALUES, create_pose_landmarker

# This script uses mediapipe to parse videos to extract coordinates of
# the user's joints. You find documentation about mediapipe here:
#  https://github.com/google-ai-edge/mediapipe/

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = BASE_DIR / "demo_data" / "demo_video_rotate.mp4"


def parse_arguments():
    current_time = time.strftime("%Y-%m-%d_%H-%M", time.localtime())
    parser = argparse.ArgumentParser(description="Extract MediaPipe pose landmarks from a video.")
    parser.add_argument("--input-video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=BASE_DIR / "demo_data" / "csv_results" / f"csv_file_{current_time}.csv",
    )
    parser.add_argument("--flip-image", action="store_true")
    parser.add_argument("--no-preview", action="store_true", help="Do not open the video preview window.")
    return parser.parse_args()


def video_to_dataframe(video_filename, flip_image=False, show_video=False):
    """Return one row per frame with x, y, z, visibility and presence of all 33 landmarks.

    The index is the frame timestamp in milliseconds.
    """
    capture = cv2.VideoCapture(str(video_filename))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_filename}")
    landmarker = create_pose_landmarker()

    rows = []
    timestamps = []
    timestamp = -1

    while True:
        # 1. read the next frame of the video
        success, image = capture.read()
        if not success:
            break  # end of the video
        if flip_image:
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

        # 4. store the values of all landmarks as one row: [nose_x, nose_y, nose_z, ...]
        if landmarks is not None:
            row = [getattr(landmark, value) for landmark in landmarks for value in LANDMARK_VALUES]
        else:
            row = [float("nan")] * len(COLUMN_NAMES)  # no person was detected in this frame
        rows.append(row)
        timestamps.append(timestamp)

        # 5. draw the pose onto the image and show it
        if show_video:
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

    frames = pd.DataFrame(rows, columns=COLUMN_NAMES, index=pd.Index(timestamps, name="timestamp", dtype=int))
    return frames


if __name__ == "__main__":
    args = parse_arguments()
    frames = video_to_dataframe(args.input_video, flip_image=args.flip_image, show_video=not args.no_preview)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    frames.round(5).to_csv(args.output_csv)
    print(f"Pose data exported to {args.output_csv}")
