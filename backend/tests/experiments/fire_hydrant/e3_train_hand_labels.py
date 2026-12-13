"""E3: YOLO11n trained on the hand-drawn labels.

Run: ~/.annotationflow/runtimes/rt-torch/venv/bin/python e3_train_hand_labels.py
"""

from train_common import train

if __name__ == "__main__":
    train("hand-labels", None)
