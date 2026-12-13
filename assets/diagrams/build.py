"""Draws the system-design diagrams used by README.md.

Run from the repository root after `npm install` in `frontend/`:

    python3 assets/diagrams/build.py

Every diagram is a stack of bands. A band is a row of cards that is either a chain
(arrows between the cards) or a group of alternatives (no arrows). Icons are read
from the installed `lucide-react` package (ISC licence, https://lucide.dev), so the
diagrams and the app share one icon set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ICONS = ROOT / "frontend" / "node_modules" / "lucide-react" / "dist" / "esm" / "icons"
OUT = Path(__file__).resolve().parent

WIDTH, MARGIN, GAP = 960, 24, 30
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, MUTED, LINE = "#252c31", "#5f6b72", "#8c989e"

# name: (solid, tint)
COLOURS = {
    "brand": ("#00978e", "#e2f6f4"),  # AnnotationFlow teal
    "blue": ("#2563eb", "#ecf3ff"),
    "violet": ("#7c3aed", "#f3eeff"),
    "cyan": ("#0e7490", "#e6f4f8"),
    "green": ("#15803d", "#e9f8ee"),
    "amber": ("#b45309", "#fef5e1"),
    "rose": ("#be123c", "#ffedf1"),
    "sky": ("#0369a1", "#e8f5fd"),
    "slate": ("#475569", "#f1f4f8"),
}


@dataclass
class Card:
    """One box: icon, title and short lines."""

    icon: str
    colour: str
    title: str
    lines: tuple[str, ...] = ()


@dataclass
class Band:
    """One row of cards."""

    cards: list[Card]
    chain: bool = True
    label: str = ""


def icon_markup(name: str) -> str:
    """Return the inner SVG elements of a Lucide icon."""
    source = (ICONS / f"{name}.js").read_text(encoding="utf-8")
    alias = re.search(r"export \{ default \} from '\./([\w-]+)\.js'", source)
    if alias:
        return icon_markup(alias.group(1))
    elements = []
    for tag, body in re.findall(r'\[\s*"(\w+)",\s*\{(.*?)\}\s*\]', source, re.DOTALL):
        attributes = re.findall(r'(\w+): "([^"]*)"', body)
        text = " ".join(f'{key}="{value}"' for key, value in attributes if key != "key")
        elements.append(f"<{tag} {text}/>")
    if not elements:
        raise ValueError(f"no shapes found for icon '{name}'")
    return "".join(elements)


def icon(name: str, x: float, y: float, size: float, stroke: str) -> str:
    """Place a Lucide icon with its top-left corner at (x, y)."""
    return (
        f'<g transform="translate({x:.1f} {y:.1f}) scale({size / 24:.4f})" fill="none" stroke="{stroke}" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{icon_markup(name)}</g>'
    )


def text(x: float, y: float, value: str, size: float, fill: str, weight: int = 400, kind: str = "line") -> str:
    """A centred line of text."""
    return (
        f'<text class="{kind}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="middle">{escape(value)}</text>'
    )


def card(item: Card, x: float, y: float, width: float, height: float) -> str:
    """Draw one card."""
    solid, tint = COLOURS[item.colour]
    middle = x + width / 2
    parts = [
        f'<rect class="card" x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" rx="14" '
        f'fill="{tint}" stroke="{solid}" stroke-opacity="0.45" stroke-width="1.5"/>',
        f'<circle cx="{middle:.1f}" cy="{y + 34:.1f}" r="21" fill="{solid}"/>',
        icon(item.icon, middle - 12, y + 22, 24, "#ffffff"),
        text(middle, y + 76, item.title, 14.5, INK, 700),
    ]
    parts += [text(middle, y + 97 + 17 * i, line, 12, MUTED) for i, line in enumerate(item.lines)]
    return "".join(parts)


def arrow(x1: float, y1: float, x2: float, y2: float) -> str:
    """A straight connector with a head at its end."""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{LINE}" stroke-width="2" '
        'stroke-linecap="round" marker-end="url(#head)"/>'
    )


def render(name: str, title: str, bands: list[Band], note: tuple[str, str] | None = None) -> None:
    """Write `<name>.svg`."""
    inner = WIDTH - 2 * MARGIN
    widest = max(len(band.cards) for band in bands)
    # One card width per diagram keeps the rows aligned; wide cards are capped so short rows stay compact.
    width = min((inner - GAP * (widest - 1)) / widest, 270.0)
    parts: list[str] = []
    y = float(MARGIN)
    for index, band in enumerate(bands):
        if index:
            parts.append(arrow(WIDTH / 2, y + 5, WIDTH / 2, y + 27))
            y += 36
        if band.label:
            parts.append(text(WIDTH / 2, y + 11, band.label.upper(), 11.5, MUTED, 700, "label"))
            y += 22
        height = 90 + 17 * max((len(c.lines) for c in band.cards), default=0)
        count = len(band.cards)
        x = (WIDTH - (count * width + (count - 1) * GAP)) / 2
        for position, item in enumerate(band.cards):
            parts.append(card(item, x, y, width, height))
            if band.chain and position < count - 1:
                parts.append(arrow(x + width + 5, y + height / 2, x + width + GAP - 7, y + height / 2))
            x += width + GAP
        y += height
    if note:
        y += 18
        parts.append(f'<rect x="{MARGIN}" y="{y:.1f}" width="{inner}" height="38" rx="19" fill="#f6f8fa"/>')
        note_icon, message = note
        approx = len(message) * 6.3
        parts.append(icon(note_icon, WIDTH / 2 - approx / 2 - 26, y + 10, 18, MUTED))
        parts.append(text(WIDTH / 2 + 4, y + 24, message, 12.5, INK, 500, "note"))
        y += 38
    total = y + MARGIN
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {total:.0f}" width="{WIDTH}" '
        f'height="{total:.0f}" role="img" font-family="{FONT}"><title>{escape(title)}</title>'
        f'<defs><marker id="head" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="5" markerHeight="5" '
        f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{LINE}"/></marker></defs>'
        f'<rect x="0.75" y="0.75" width="{WIDTH - 1.5}" height="{total - 1.5:.0f}" rx="18" fill="#ffffff" '
        f'stroke="#d0d7de" stroke-width="1.5"/>{"".join(parts)}</svg>\n'
    )
    (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")


def section_icon(name: str, glyph: str, colour: str) -> None:
    """Write a small round icon used next to a heading."""
    solid, _ = COLOURS[colour]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32">'
        f'<circle cx="16" cy="16" r="16" fill="{solid}"/>{icon(glyph, 7, 7, 18, "#ffffff")}</svg>\n'
    )
    (OUT / "icons").mkdir(exist_ok=True)
    (OUT / "icons" / f"{name}.svg").write_text(svg, encoding="utf-8")


C, B = Card, Band


def main() -> None:
    """Draw every diagram and heading icon."""
    render(
        "overview",
        "The pipeline from import to export",
        [
            B(
                [
                    C("folder-input", "blue", "Import", ("images, archives,", "Drive or video")),
                    C("copy-check", "sky", "Clean", ("check and remove", "exact duplicates")),
                    C("shield-check", "rose", "Privacy", ("blur faces and", "licence plates")),
                    C("sun", "amber", "Enhance", ("light, colour", "and detail")),
                    C("file-archive", "cyan", "Compress", ("resize and", "re-encode")),
                ],
                label="prepare",
            ),
            B(
                [
                    C("copy-plus", "violet", "Augment", ("extra training", "copies")),
                    C("scan-search", "brand", "Detect", ("draw boxes with", "your model")),
                    C("split", "green", "Split", ("train, validation", "and test")),
                    C("package-check", "slate", "Export", ("YOLO, COCO,", "VOC and ZIP")),
                ],
                label="annotate and ship",
            ),
        ],
        ("info", "Privacy, Enhance, Compress and Augment are optional. The order is always the same."),
    )

    render(
        "architecture",
        "How the application is built",
        [
            B(
                [
                    C("monitor", "blue", "Interface", ("React in your browser",)),
                    C("server", "cyan", "API", ("FastAPI on 127.0.0.1",)),
                    C("database", "slate", "Queue", ("SQLite: jobs and events",)),
                    C("cog", "brand", "Worker", ("runs the pipeline",)),
                ]
            ),
            B(
                [
                    C("box", "sky", "rt-onnx", ("ONNX Runtime",)),
                    C("flame", "rose", "rt-torch", ("PyTorch, Ultralytics,", "RF-DETR")),
                    C("sparkles", "violet", "rt-transformers", ("Transformers, SAM,", "text-prompt models")),
                    C("layers", "amber", "rt-tf", ("TensorFlow, Keras,", "LiteRT")),
                ],
                chain=False,
                label="the worker starts a separate process and environment for each model family",
            ),
        ],
        ("unplug", "The core never imports a deep-learning framework, so model libraries cannot collide."),
    )

    render(
        "import",
        "Import pipeline",
        [
            B(
                [
                    C("upload", "blue", "Upload", ("from your browser",)),
                    C("folder-open", "cyan", "Local folder", ("copy, move or", "reference in place")),
                    C("file-archive", "violet", "Archive", ("ZIP or TAR",)),
                    C("link", "green", "Google Drive", ("public link only",)),
                    C("film", "brand", "Video", ("frames, near-identical", "ones dropped")),
                ],
                chain=False,
                label="pick a source",
            ),
            B(
                [
                    C("shield-alert", "rose", "Safety checks", ("no path escapes or links,", "size and count limits")),
                    C("list-checks", "slate", "Report", ("every file is logged",)),
                    C("images", "blue", "Import set", ("ready for a run",)),
                ]
            ),
        ],
    )

    render(
        "clean",
        "Validation and duplicate removal",
        [
            B(
                [
                    C("image", "blue", "Original", ("any imported file",)),
                    C("fingerprint", "violet", "Fingerprint", ("sha256 of the bytes",)),
                    C("copy-x", "rose", "Duplicate?", ("exact copies are", "set aside")),
                    C("file-check", "green", "Normalise", ("upright RGB JPEG",)),
                ]
            )
        ],
        ("info", "A broken or unsupported file is marked failed and logged. The run continues."),
    )

    render(
        "privacy",
        "Face and licence-plate blurring",
        [
            B(
                [
                    C("download", "slate", "Two small models", ("downloaded once,", "after you confirm")),
                    C("scan-face", "rose", "Find faces", ("YuNet",)),
                    C("car", "amber", "Find plates", ("LPD-YuNet",)),
                    C("eye-off", "violet", "Blur", ("box grown by a margin,", "then Gaussian blur")),
                    C("save", "green", "Save", ("only changed images", "are rewritten")),
                ]
            )
        ],
        ("triangle-alert", "Blurring reduces but does not guarantee anonymity. Review images before publishing."),
    )

    render(
        "enhance",
        "Quality enhancement",
        [
            B(
                [
                    C("moon", "slate", "Dark only?", ("optionally skip", "bright images")),
                    C("palette", "amber", "Colour and light", ("white balance,", "gamma, CLAHE")),
                    C("eraser", "sky", "Noise", ("denoise,", "bilateral filter")),
                    C("focus", "violet", "Detail", ("sharpen,", "detail enhance")),
                    C("save", "green", "Save", ("brightness change", "is logged")),
                ]
            )
        ],
        ("info", "Only the operations you switch on run, as one chain."),
    )

    render(
        "compress",
        "Compression",
        [
            B(
                [
                    C("scaling", "blue", "Size", ("resize the longest side", "or letterbox")),
                    C("palette", "violet", "Colours", ("optional colour", "quantisation")),
                    C("file-archive", "cyan", "Encode", ("JPEG, WebP,", "AVIF or PNG")),
                    C("scale", "amber", "Compare", ("size and PSNR", "are logged")),
                    C("save", "green", "Keep the best", ("original kept if only", "re-encoding grows it")),
                ]
            )
        ],
        ("info", "Existing boxes move with the pixels, so labels stay on their objects."),
    )

    render(
        "augment",
        "Augmentation",
        [
            B([C("image", "blue", "One source image", ("after the steps above",))]),
            B(
                [
                    C("flip-horizontal-2", "violet", "Geometry", ("flip, rotate",)),
                    C("sun", "amber", "Light and colour", ("brightness, contrast,", "gamma, HSV shift")),
                    C("sparkle", "rose", "Noise and blur", ("noise, Gaussian,", "motion, median")),
                ],
                chain=False,
                label="each operation you add makes one full copy set",
            ),
            B([C("images", "green", "Originals and copies", ("detected like any image",))]),
        ],
        ("info", "The same seed gives the same copies. A source and its copies never cross splits."),
    )

    render(
        "detect",
        "Detection",
        [
            B(
                [
                    C("cloud", "violet", "Roboflow workflow", ("images are uploaded",)),
                    C("library", "brand", "Catalog model", ("runs on your computer",)),
                    C("user-cog", "cyan", "Your own model", ("runs on your computer",)),
                ],
                chain=False,
                label="one of three sources",
            ),
            B(
                [
                    C("scan-search", "blue", "Predict", ("boxes, class", "and score")),
                    C("sliders-horizontal", "amber", "Filter", ("confidence, NMS,", "chosen classes")),
                    C("crop", "rose", "Refine", ("optional SAM 2.1", "tightens boxes")),
                    C("tags", "green", "Labels", ("stable class ids",)),
                ]
            ),
        ],
        ("info", "A SAM box replaces the original only if they overlap enough (IoU 0.5 or more)."),
    )

    render(
        "split-export",
        "Split and export",
        [
            B(
                [
                    C("tags", "blue", "Annotated images", ("with their boxes",)),
                    C("group", "violet", "Group", ("copies and video", "frames stay together")),
                    C("split", "green", "Split", ("train, validation, test", "80 / 10 / 10 by default")),
                ]
            ),
            B(
                [
                    C("file-text", "brand", "Labels", ("YOLO, COCO,", "Pascal VOC")),
                    C("square-dashed", "rose", "Drawn boxes", ("optional preview", "images")),
                    C("chart-column", "amber", "Statistics", ("JSON and CSV",)),
                    C("scroll-text", "slate", "Logs and README", ("travel with", "the dataset")),
                    C("package", "cyan", "ZIP", ("one download",)),
                ],
                chain=False,
                label="written to the dataset",
            ),
        ],
    )

    render(
        "download",
        "Model download",
        [
            B(
                [
                    C("mouse-pointer-click", "blue", "You pick a model", ("size and licence", "are shown")),
                    C("file-signature", "violet", "Accept licence", ("nothing starts", "without it")),
                    C("key-round", "amber", "Token if needed", ("kept in memory,", "never saved")),
                    C("hard-drive", "slate", "Check source", ("files unchanged and", "enough disk space")),
                ]
            ),
            B(
                [
                    C("download", "sky", "Stream", ("HTTPS, pause", "and resume")),
                    C("fingerprint", "rose", "Verify", ("size and sha256", "of every file")),
                    C("folder-check", "cyan", "Move into place", ("only after it passes",)),
                    C("circle-check", "green", "Ready", ("selectable in", "the sidebar")),
                ]
            ),
        ],
        ("refresh-cw", "Network trouble: 3 retries, then paused. A bad checksum is retried once, then fails."),
    )

    render(
        "runtime",
        "Runtime installation and model hosting",
        [
            B(
                [
                    C("circle-help", "blue", "Confirm", ("the app asks", "before installing")),
                    C("package-plus", "violet", "Build", ("Python 3.12 and its", "own environment")),
                    C("boxes", "amber", "Packages", ("only what this", "family needs")),
                    C("stethoscope", "rose", "Smoke test", ("the host must answer",)),
                    C("circle-check", "green", "Ready", ("a failed install", "is removed")),
                ],
                label="install once",
            ),
            B(
                [
                    C("play", "brand", "Load", ("one model per host",)),
                    C("messages-square", "cyan", "Talk", ("JSON lines between", "worker and host")),
                    C("timer", "slate", "Unload", ("after 5 idle minutes", "or when you click")),
                ],
                label="every run",
            ),
        ],
    )

    render(
        "custom-model",
        "Adding your own model",
        [
            B(
                [
                    C("upload", "blue", "Add files", ("upload or pick", "a local path")),
                    C("search-code", "violet", "Inspect", ("format is read", "without running it")),
                    C("pencil", "amber", "Confirm", ("classes, input size,", "decoder")),
                    C("shield-alert", "rose", "Trust", ("opt in for files that", "can run code")),
                ]
            ),
            B(
                [
                    C("copy", "slate", "Copy or link", ("sha256 pinned",)),
                    C("flask-conical", "cyan", "Test", ("try it on one image",)),
                    C("circle-check", "green", "Use it", ("listed with your", "other models")),
                ]
            ),
        ],
        ("file-code", "adapter.py is shown to you first, and its hash must still match when it is loaded."),
    )

    render(
        "onnx-export",
        "Exporting a model to ONNX",
        [
            B(
                [
                    C("box", "blue", "Supported model", ("Ultralytics, RT-DETR", "or D-FINE")),
                    C("cog", "violet", "Export", ("inside its own runtime",)),
                    C("file-output", "cyan", "ONNX file", ("original untouched",)),
                    C("circle-check", "green", "My models", ("ready to select",)),
                ]
            )
        ],
    )

    render(
        "jobs",
        "Job queue, live progress and recovery",
        [
            B(
                [
                    C("list-checks", "blue", "Plan", ("image count, time,", "disk and warnings")),
                    C("play", "violet", "Start", ("saved as a queued job",)),
                    C("cog", "brand", "Run", ("worker takes it", "stage by stage")),
                    C("radio", "cyan", "Follow", ("live progress", "and log lines")),
                    C("flag", "green", "Finish", ("completed, failed", "or cancelled")),
                ]
            )
        ],
        ("rotate-ccw", "If a worker dies, its job goes back to the queue, at most 3 attempts."),
    )

    render(
        "data-flow",
        "What leaves your computer",
        [
            B(
                [
                    C("images", "blue", "Your images", ("and labels",)),
                    C("monitor", "green", "Your computer", ("local models do", "all the work")),
                    C("hard-drive", "cyan", "Your disk", ("datasets and logs",)),
                ],
                label="default",
            ),
            B(
                [
                    C("cloud-upload", "rose", "Roboflow", ("receives images only", "if you choose it")),
                    C("download", "amber", "Model hubs", ("send files to you,", "after you confirm")),
                    C("package", "slate", "Package index", ("sends runtime libraries,", "after you confirm")),
                    C("link", "violet", "Google Drive", ("sends the files of a", "link you paste")),
                ],
                chain=False,
                label="when something does use the network",
            ),
        ],
        ("lock", "The app listens on 127.0.0.1 only. Changes require an app-specific request header."),
    )

    render(
        "secrets",
        "How keys and tokens are handled",
        [
            B(
                [
                    C("key-round", "amber", "You type it", ("Roboflow key or", "hub token")),
                    C("memory-stick", "violet", "Held in memory", ("expires on its own",)),
                    C("arrow-right-left", "blue", "Taken once", ("by the worker, over", "loopback only")),
                    C("trash-2", "rose", "Forgotten", ("when the run ends",)),
                ]
            )
        ],
        ("eye-off", "Not written to the database, job files or presets, and redacted from logs."),
    )

    for name, glyph, colour in (
        ("overview", "workflow", "brand"),
        ("import", "folder-input", "blue"),
        ("clean", "copy-check", "sky"),
        ("privacy", "shield-check", "rose"),
        ("enhance", "sun", "amber"),
        ("compress", "file-archive", "cyan"),
        ("augment", "copy-plus", "violet"),
        ("detect", "scan-search", "brand"),
        ("split-export", "package-check", "green"),
        ("download", "download", "sky"),
        ("runtime", "boxes", "violet"),
        ("custom-model", "user-cog", "cyan"),
        ("onnx-export", "file-output", "blue"),
        ("jobs", "radio", "green"),
        ("workspace", "layout-dashboard", "slate"),
        ("data-flow", "lock", "rose"),
        ("secrets", "key-round", "amber"),
        ("architecture", "server", "slate"),
    ):
        section_icon(name, glyph, colour)


if __name__ == "__main__":
    main()
