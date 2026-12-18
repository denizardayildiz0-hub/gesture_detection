import argparse
from pathlib import Path

import pandas as pd
# Example parameters:
#   --predicted_events_csv=demo_data/demo_video_rotate_perfect_predicted_events.csv
#   --ground_truth_csv=demo_data/demo_video_rotate_only_ground_truth.csv


AVAILABLE_GESTURES = ["idle", "swipe_left", "swipe_right", "rotate"]


def read_command_line_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted_events_csv",
                        type=Path,
                        help="CSV file containing a column 'events' with the events predicted by your model",
                        required=True)
    parser.add_argument("--ground_truth_csv",
                        type=Path,
                        help="CSV file containing a column 'ground_truth' with the correct gesture for each frame (may be the same file as 'predicted_events_csv')",
                        required=True)

    return parser.parse_args()


def read_data(arguments):
    events = pd.read_csv(str(Path(arguments.predicted_events_csv)))
    ground_truth = pd.read_csv(str(Path(arguments.ground_truth_csv)))

    if "events" not in events:
        raise ValueError("Predictions CSV must contain an 'events' column.")
    if "ground_truth" not in ground_truth:
        raise ValueError("Ground-truth CSV must contain a 'ground_truth' column.")
    if len(events) != len(ground_truth):
        raise ValueError("Events and ground-truth CSV files are not of the same length.")

    # drop rows where no ground truth is given
    rows_to_drop = ground_truth["ground_truth"].isna().values
    ground_truth = ground_truth[~rows_to_drop]
    events = events[~rows_to_drop]

    return events, ground_truth


def count_individual_gestures(expected_events):
    previous = expected_events.shift(fill_value="idle")
    return int(((expected_events != "idle") & (expected_events != previous)).sum())


def calculate_scores(events_df, ground_truth_df, bonus=10, malus=0.2):
    predicted_events = events_df["events"]
    expected_events = ground_truth_df["ground_truth"]

    if len(predicted_events) != len(expected_events):
        raise ValueError("The CSV files differ in length.")

    invalid_events = sorted(set(predicted_events.dropna()) - set(AVAILABLE_GESTURES))
    invalid_ground_truth = sorted(set(expected_events.dropna()) - set(AVAILABLE_GESTURES))
    if predicted_events.isna().any():
        raise ValueError("Predictions contain empty events.")
    if invalid_events:
        raise ValueError(f"Unknown predicted event(s): {', '.join(invalid_events)}")
    if invalid_ground_truth:
        raise ValueError(f"Unknown ground-truth gesture(s): {', '.join(invalid_ground_truth)}")

    num_frames = len(expected_events)
    num_total_gestures = count_individual_gestures(expected_events)
    if num_total_gestures == 0:
        raise ValueError("The ground-truth CSV contains no gestures to score.")

    last_frame_gesture = "idle"
    current_gesture_detected = False

    marks = 0

    for frame_idx in range(num_frames):
        current_gesture = expected_events.iloc[frame_idx]
        current_event = predicted_events.iloc[frame_idx]

        if last_frame_gesture != current_gesture:
            if last_frame_gesture != "idle" and not current_gesture_detected:
                marks -= malus
            current_gesture_detected = False

        event_fired = current_event != "idle"
        gesture_in_progress = current_gesture != "idle"

        fired_wrong_event = gesture_in_progress and \
                            event_fired and \
                            current_event != current_gesture

        fired_event_but_no_gesture_in_progress = event_fired and not gesture_in_progress
        fired_event_more_than_once = event_fired and current_gesture_detected

        if fired_event_but_no_gesture_in_progress or \
                fired_event_more_than_once or \
                fired_wrong_event:
            marks -= malus
        elif gesture_in_progress and current_event == current_gesture:
            marks += 1
            current_gesture_detected = True

        last_frame_gesture = current_gesture

    if last_frame_gesture != "idle" and not current_gesture_detected:
        marks -= malus

    total_points = num_total_gestures
    score = min(max((marks / total_points) * 100 + bonus, 0), 100)

    print("marks: %.1f/%d" % (marks, total_points))
    print("performance score: %.2f%%" % score)
    return score


if __name__ == "__main__":
    cli_args = read_command_line_arguments()
    predicted_data, ground_truth_data = read_data(cli_args)
    calculate_scores(predicted_data, ground_truth_data)
