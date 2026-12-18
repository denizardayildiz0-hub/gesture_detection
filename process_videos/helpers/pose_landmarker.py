from pathlib import Path
from urllib.request import urlretrieve

import mediapipe as mp

# This module only contains the setup of the MediaPipe Pose Landmarker (Tasks API):
# downloading the model file and creating the landmarker. The loop that actually
# processes the frames is in live_video_feed.py and video_to_csv.py.
# You find documentation about the Pose Landmarker here:
#  https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
MODEL_PATH = Path(__file__).parents[1] / "models" / "pose_landmarker_full.task"

# the 33 landmark names in MediaPipe order, e.g. "nose", "left_wrist", "mouth_left"
LANDMARK_NAMES = [landmark.name.lower() for landmark in mp.tasks.vision.PoseLandmark]
# values MediaPipe returns for every landmark
LANDMARK_VALUES = ["x", "y", "z", "visibility", "presence"]
# column names of the CSV files, e.g. "nose_x", "nose_y", ..., "left_wrist_visibility", ...
COLUMN_NAMES = [f"{name}_{value}" for name in LANDMARK_NAMES for value in LANDMARK_VALUES]


def create_pose_landmarker():
    """Create the MediaPipe pose landmarker. The model file is downloaded on the first call."""
    if not MODEL_PATH.is_file():
        print(f"Downloading MediaPipe pose model to {MODEL_PATH} ...")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(MODEL_URL, MODEL_PATH)

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)
