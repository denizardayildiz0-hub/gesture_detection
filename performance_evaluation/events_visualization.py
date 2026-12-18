import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Example parameters:
#   --predicted_events_csv=demo_data/demo_video_rotate_perfect_predicted_events.csv
#   --ground_truth_csv=demo_data/demo_video_rotate_only_ground_truth.csv


CATEGORIES = ["idle", "rotate", "swipe_left", "swipe_right"]


def read_command_line_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted_events_csv", type=Path, required=True)
    parser.add_argument("--ground_truth_csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("events_visualization.png"))
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def encode_categories(values, column_name):
    categorical = pd.Categorical(values, categories=CATEGORIES)
    if (categorical.codes < 0).any():
        invalid = sorted(set(values[categorical.codes < 0].dropna()))
        raise ValueError(f"Unknown value(s) in '{column_name}': {', '.join(invalid)}")
    return np.eye(len(CATEGORIES), dtype=np.uint8)[categorical.codes]


def main():
    args = read_command_line_arguments()
    events = pd.read_csv(str(Path(args.predicted_events_csv)))
    ground_truth = pd.read_csv(str(Path(args.ground_truth_csv)))
    if "events" not in events or "ground_truth" not in ground_truth:
        raise ValueError("The input files need 'events' and 'ground_truth' columns.")
    if len(events) != len(ground_truth):
        raise ValueError("Events and ground-truth CSV files are not of the same length.")

    prediction_oh = encode_categories(events["events"], "events")
    ground_truth_oh = encode_categories(ground_truth["ground_truth"], "ground_truth")
    ground_truth_oh[prediction_oh > 0] = 2

    px = 1 / plt.rcParams["figure.dpi"]
    fig, ax = plt.subplots(figsize=(10, (prediction_oh.shape[0] + 30) * px))
    ax.imshow(ground_truth_oh[:, 1:], aspect="auto", interpolation="none")
    ax.set_title("events")
    ax.set_yticks(range(0, len(prediction_oh), 100))
    ax.set_xticks(range(len(CATEGORIES) - 1))
    ax.set_xticklabels(CATEGORIES[1:])
    ax.xaxis.tick_top()
    fig.tight_layout()
    fig.savefig(args.output)
    print(f"Visualization saved to {args.output}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()

