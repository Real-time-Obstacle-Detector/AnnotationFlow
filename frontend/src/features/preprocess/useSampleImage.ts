/** The first file of the selected import: previews run on it. */
import { useImportFiles } from "../../api/hooks";
import { useWorkspace } from "../shell/workspace";

export interface SampleImage {
  import_id: string;
  file_id: string;
}

export function useSampleImage(): SampleImage | null {
  const { settings } = useWorkspace();
  const files = useImportFiles(settings.importId, 1);
  const first = files.data?.items[0];
  if (!settings.importId || !first) return null;
  return { import_id: settings.importId, file_id: first.file_id };
}
