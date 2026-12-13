"""E1: COCO-trained YOLO26n.

Run: uv run --no-project --with httpx --with pycocotools --with pillow \
    --with pyyaml --with numpy python e1_coco_yolo26n.py
"""

from app_run import run

run("coco-yolo26n_conf0.25", "yolo26-n", 0.25)
run("coco-yolo26n_conf0.001", "yolo26-n", 0.001)
