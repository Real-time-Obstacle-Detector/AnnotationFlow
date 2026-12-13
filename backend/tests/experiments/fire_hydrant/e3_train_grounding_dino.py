"""E3: YOLO11n trained on Grounding DINO labels.

Run: ~/.annotationflow/runtimes/rt-torch/venv/bin/python e3_train_grounding_dino.py
"""

from train_common import train

if __name__ == "__main__":
    train("grounding-dino-labels", "grounding-dino_conf0.25")
