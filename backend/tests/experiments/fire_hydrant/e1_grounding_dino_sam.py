"""E1: Grounding DINO tiny with SAM 2.1 tiny box refinement.

Run: uv run --no-project --with httpx --with pycocotools --with pillow \
    --with pyyaml --with numpy python e1_grounding_dino_sam.py
"""

from app_run import run

run("grounding-dino-sam_conf0.25", "grounding-dino-tiny", 0.25, prompts=["fire hydrant"], refine="sam2.1-tiny")
