/** Logo components. Each SVG is imported as a URL and shown with `<img>`. */
import googledrive from "./googledrive.svg";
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
