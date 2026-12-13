"""E1: Grounding DINO tiny with the text prompt 'fire hydrant'.

Run: uv run --no-project --with httpx --with pycocotools --with pillow \
    --with pyyaml --with numpy python e1_grounding_dino.py
"""

from app_run import run

run("grounding-dino_conf0.25", "grounding-dino-tiny", 0.25, prompts=["fire hydrant"])
