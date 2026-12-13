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
import annotationflowMark from "./annotationflow-mark.svg";
import annotationflowMarkOnDark from "./annotationflow-mark-on-dark.svg";
import walksentryLogo from "./walksentry-logo.svg";
import walksentryMark from "./walksentry-mark.svg";
import walksentryMarkOnDark from "./walksentry-mark-on-dark.svg";

interface LogoProps {
  height?: number;
  className?: string;
}

function make(src: string, alt: string, extra = "") {
  return function Logo({ height = 24, className = "" }: LogoProps) {
    return <img src={src} alt={alt} height={height} className={`${extra} ${className}`.trim() || undefined} style={{ height, width: "auto" }} />;
  };
}

const MarkOnLight = make(walksentryMark, "Walksentry", "on-light");
const MarkOnDark = make(walksentryMarkOnDark, "Walksentry", "on-dark");

export function WalksentryMark(props: LogoProps) {
  return (
    <>
      <MarkOnLight {...props} />
      <MarkOnDark {...props} />
    </>
  );
}
const AfOnLight = make(annotationflowMark, "AnnotationFlow", "on-light");
const AfOnDark = make(annotationflowMarkOnDark, "AnnotationFlow", "on-dark");

/** The AnnotationFlow mark (AF with the flow arrow), in the version that suits the theme. */
export function AnnotationFlowMark(props: LogoProps) {
  return (
    <>
      <AfOnLight {...props} />
      <AfOnDark {...props} />
    </>
  );
}
export const WalksentryLogo = make(walksentryLogo, "Walksentry");
export const RoboflowLogo = make(roboflow, "Roboflow", "logo-mono");
export const GoogleDriveLogo = make(googledrive, "Google Drive", "logo-mono");
export const HuggingFaceLogo = make(huggingface, "Hugging Face", "logo-mono");
export const KerasLogo = make(keras, "Keras", "logo-mono");
export const OnnxLogo = make(onnx, "ONNX", "logo-mono");
export const PyTorchLogo = make(pytorch, "PyTorch", "logo-mono");
export const TensorFlowLogo = make(tensorflow, "TensorFlow", "logo-mono");
export const UltralyticsLogo = make(ultralytics, "Ultralytics", "logo-mono");
export const GitHubLogo = make(github, "GitHub", "logo-mono");
export const KaggleLogo = make(kaggle, "Kaggle", "logo-mono");
