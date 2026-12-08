/** Logo components. Each SVG is imported as a URL and shown with `<img>`. */
import github from "./github.svg";
import googledrive from "./googledrive.svg";
import huggingface from "./huggingface.svg";
import kaggle from "./kaggle.svg";
import keras from "./keras.svg";
import onnx from "./onnx.svg";
import pytorch from "./pytorch.svg";
import tensorflow from "./tensorflow.svg";
import ultralytics from "./ultralytics.svg";
import roboflow from "./roboflow.svg";
import walksentryLogo from "./walksentry-logo.svg";
import walksentryMark from "./walksentry-mark.svg";

interface LogoProps {
  height?: number;
  className?: string;
}

function make(src: string, alt: string) {
  return function Logo({ height = 24, className }: LogoProps) {
    return <img src={src} alt={alt} height={height} className={className} style={{ height, width: "auto" }} />;
  };
}

export const WalksentryMark = make(walksentryMark, "Walksentry");
export const WalksentryLogo = make(walksentryLogo, "Walksentry");
export const RoboflowLogo = make(roboflow, "Roboflow");
export const GoogleDriveLogo = make(googledrive, "Google Drive");
export const HuggingFaceLogo = make(huggingface, "Hugging Face");
export const KerasLogo = make(keras, "Keras");
export const OnnxLogo = make(onnx, "ONNX");
export const PyTorchLogo = make(pytorch, "PyTorch");
export const TensorFlowLogo = make(tensorflow, "TensorFlow");
export const UltralyticsLogo = make(ultralytics, "Ultralytics");
export const GitHubLogo = make(github, "GitHub");
export const KaggleLogo = make(kaggle, "Kaggle");
