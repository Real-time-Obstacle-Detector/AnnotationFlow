"""E1: ROD YOLO26n (trained on 205 of these images; only the 25 test images are unseen).

Run: uv run --no-project --with httpx --with pycocotools --with pillow \
    --with pyyaml --with numpy python e1_rod_yolo26n.py
"""

from app_run import run

run("rod-yolo26n_conf0.25", "rod-yolo26n", 0.25)
run("rod-yolo26n_conf0.001", "rod-yolo26n", 0.001)
