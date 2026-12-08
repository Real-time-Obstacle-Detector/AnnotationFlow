/** Parser for the log search box: `#tag`, `level:warning`, `image:name.jpg`, `stage:detect`, free text. */

export interface LogFilter {
  tags: string[];
  level?: string;
  image?: string;
  stage?: string;
  text: string;
}

export const LEVELS = ["debug", "info", "warning", "error"] as const;

export function parseLogQuery(input: string): LogFilter {
  const filter: LogFilter = { tags: [], text: "" };
  const words: string[] = [];
  for (const token of input.split(/\s+/).filter(Boolean)) {
    if (token.startsWith("#") && token.length > 1) {
      const tag = token.toLowerCase();
      if (!filter.tags.includes(tag)) filter.tags.push(tag);
    } else if (/^level:/i.test(token) && token.length > 6) {
      filter.level = token.slice(6).toLowerCase();
    } else if (/^image:/i.test(token) && token.length > 6) {
      filter.image = token.slice(6);
    } else if (/^stage:/i.test(token) && token.length > 6) {
      filter.stage = token.slice(6).toLowerCase();
    } else {
      words.push(token);
    }
  }
  filter.text = words.join(" ");
  return filter;
}

export function formatLogQuery(filter: LogFilter): string {
  return [
    ...filter.tags,
    filter.level ? `level:${filter.level}` : "",
    filter.stage ? `stage:${filter.stage}` : "",
    filter.image ? `image:${filter.image}` : "",
    filter.text,
  ]
    .filter(Boolean)
    .join(" ");
}

/** Add the tag to the query, or remove it when it is already there. */
export function toggleTag(input: string, tag: string): string {
  const filter = parseLogQuery(input);
  const wanted = tag.toLowerCase();
  filter.tags = filter.tags.includes(wanted) ? filter.tags.filter((t) => t !== wanted) : [...filter.tags, wanted];
  return formatLogQuery(filter);
}
