# Changelog

All notable changes to AnnotationFlow, developed by [Abtin Zandi](https://github.com/Abtinz).

The format follows [Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/).

## Unreleased

### Changed
- New AnnotationFlow logo (AF with the flow arrow) and favicons; the colour palette moves from orange to charcoal and teal,
  in the light and dark themes, the diagrams and the drawn-box class colours.

## 0.2.0 - pre-release

### Added
- Model catalog with resumable, checksum-verified downloads: Walksentry ROD, YOLO26, YOLO11, YOLOX, RF-DETR,
  D-FINE, RT-DETRv2 and DETR.
- Detection from typed object names: Grounding DINO, OWLv2, Florence-2, YOLO-World and YOLOE.
- Box refinement with SAM 2.1.
- Your own models: ONNX, PyTorch, TensorFlow, Keras, TFLite and Hugging Face detectors.
- Isolated runtime environments, installed on request.
- ONNX export for Ultralytics, RT-DETR and D-FINE models.
- Folder, archive, Google Drive and video imports.
- Face and plate blurring, image enhancement, compression and augmentation, with previews.
- COCO and Pascal VOC export, drawn-box images, statistics and searchable logs.
- Presets, dark theme and a rebuilt web interface.

### Changed
- Jobs run from a SQLite queue in a separate worker process, with live progress events.
- The API lives under `/api/v1`; the 0.1 routes still work.

### Fixed
- A clean setup installs every package the application needs.

## 0.1.0

### Added
- Image upload, JPEG normalisation and exact-duplicate removal.
- Annotation through a Roboflow workflow.
- YOLO labels, train/validation/test split and dataset ZIP.
