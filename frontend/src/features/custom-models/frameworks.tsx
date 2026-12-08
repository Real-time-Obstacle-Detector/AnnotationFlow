/** The framework tiles of the Add-your-model flow and the logo of every spec format. */
import { Boxes, Code2 } from "lucide-react";

import {
  HuggingFaceLogo,
  KerasLogo,
  OnnxLogo,
  PyTorchLogo,
  TensorFlowLogo,
  UltralyticsLogo,
} from "../../assets/logos";

export interface Framework {
  /** `framework_hint` sent to inspect. */
  id: string;
  title: string;
  accepts: string;
}

export const FRAMEWORKS: Framework[] = [
  { id: "ultralytics", title: "Ultralytics", accepts: ".pt" },
  { id: "onnx", title: "ONNX", accepts: ".onnx" },
  { id: "torchscript", title: "TorchScript", accepts: ".torchscript, .pt" },
  { id: "tflite", title: "LiteRT (TFLite)", accepts: ".tflite" },
  { id: "tf_savedmodel", title: "TensorFlow", accepts: "SavedModel folder" },
  { id: "keras", title: "Keras", accepts: ".keras, .h5" },
  { id: "huggingface", title: "Hugging Face", accepts: "model folder" },
  { id: "rfdetr", title: "RF-DETR", accepts: ".pth" },
  { id: "torch_adapter", title: "PyTorch with custom code", accepts: "weights + adapter.py" },
];

export const FORMAT_LABEL: Record<string, string> = {
  ultralytics_pt: "Ultralytics",
  torchscript: "TorchScript",
  torch_adapter: "PyTorch adapter",
  rfdetr: "RF-DETR",
  onnx: "ONNX",
  hf_detector: "Transformers",
  tf_savedmodel: "SavedModel",
  keras: "Keras",
  tflite: "TFLite",
};

export function FrameworkLogo({ id, height = 24 }: { id: string; height?: number }) {
  switch (id) {
    case "ultralytics":
    case "ultralytics_pt":
      return <UltralyticsLogo height={height} />;
    case "onnx":
      return <OnnxLogo height={height} />;
    case "torchscript":
      return <PyTorchLogo height={height} />;
    case "tf_savedmodel":
      return <TensorFlowLogo height={height} />;
    case "tflite":
      // LiteRT has no icon in our logo source: the TensorFlow mark with a "Lite" label (LOGOS.md).
      return (
        <span className="logo-lite">
          <TensorFlowLogo height={height} />
          <span>Lite</span>
        </span>
      );
    case "keras":
      return <KerasLogo height={height} />;
    case "huggingface":
    case "hf_detector":
      return <HuggingFaceLogo height={height} />;
    case "torch_adapter":
      return <Code2 size={height} aria-hidden />;
    default:
      return <Boxes size={height} aria-hidden />;
  }
}
