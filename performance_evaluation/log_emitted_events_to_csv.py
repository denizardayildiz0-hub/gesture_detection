import argparse
import random
from pathlib import Path

import pandas as pd
# Example parameters:
#   --input_frames_csv=demo_data/demo_video_rotate_frames.csv
#   --output_csv_name=demo_video_rotate_predicted_events.csv


class DemoApplication:
    available_gestures = ["idle", "swipe_left", "swipe_right", "rotate"]
    weights = [0.97, 0.01, 0.01, 0.01]

    def compute_events(self, frames):
        # Simulate live prediction: only use the current and previous frames here,
        # never future frames. Replace this demo implementation with your model.
        return random.choices(self.available_gestures, weights=self.weights, k=len(frames))


def read_command_line_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_frames_csv",
        type=Path,
        help="CSV file containing the video transcription from MediaPipe",
        required=True,
    )
    parser.add_argument(
        "--output_csv_name",
        help="name of the output CSV file",
        default="demo_video_rotate_predicted_events.csv",
    )
    return parser.parse_args()


def main():
    args = read_command_line_arguments()
    input_path = Path(args.input_frames_csv)
    frames = pd.read_csv(str(input_path), index_col="timestamp")
    frames.index = frames.index.astype(int)

    my_model = DemoApplication()
    events = pd.DataFrame({"events": my_model.compute_events(frames)}, index=frames.index)
    events.index.name = "timestamp"

    output_directory = input_path.parent / "csv_results"
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / args.output_csv_name
    events.to_csv(output_path, index=True)
    print(f"events exported to {output_path}")


if __name__ == "__main__":
    main()
