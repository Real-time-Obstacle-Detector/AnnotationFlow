"""E3: YOLO11n trained on Grounding DINO + SAM 2.1 labels.

Run: ~/.annotationflow/runtimes/rt-torch/venv/bin/python e3_train_grounding_dino_sam.py
"""

from train_common import train

if __name__ == "__main__":
    train("grounding-dino-sam-labels", "grounding-dino-sam_conf0.25")
