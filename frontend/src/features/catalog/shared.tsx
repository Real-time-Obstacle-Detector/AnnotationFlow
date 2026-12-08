/** Licence badge, publisher and platform logos shared by the catalog screens. */
import { Link2 } from "lucide-react";

import { GitHubLogo, HuggingFaceLogo, KaggleLogo, RoboflowLogo, UltralyticsLogo, WalksentryMark } from "../../assets/logos";
import { Badge } from "../../components/ui";

export const FAMILY_LABEL: Record<string, string> = {
  rod: "Walksentry ROD",
  yolo: "Ultralytics YOLO",
  yolox: "YOLOX",
  "rf-detr": "RF-DETR",
  "d-fine": "D-FINE",
  "rt-detr": "RT-DETR",
  detr: "DETR",
  "open-vocab": "Open vocabulary",
  segment: "Segment assist",
};

export function LicenseBadge({ license }: { license: { spdx: string; group: string } }) {
  const tone = license.group === "permissive" ? "success" : license.group === "agpl" ? "warning" : "neutral";
  return <Badge tone={tone}>{license.spdx}</Badge>;
}

export function BrandLogo({ id, height = 24 }: { id: string; height?: number }) {
  switch (id) {
    case "walksentry":
      return <WalksentryMark height={height} />;
    case "ultralytics":
      return <UltralyticsLogo height={height} />;
    case "huggingface":
      return <HuggingFaceLogo height={height} />;
    case "roboflow":
      return <RoboflowLogo height={height} />;
    case "kaggle":
      return <KaggleLogo height={height} />;
    case "github":
      return <GitHubLogo height={height} />;
    default:
      return <Link2 size={height} aria-hidden />;
  }
}

export const PLATFORM_LABEL: Record<string, string> = { huggingface: "Hugging Face", kaggle: "Kaggle", github: "GitHub", url: "the publisher" };
