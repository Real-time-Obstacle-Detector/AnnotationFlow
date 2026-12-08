import { formatLogQuery, parseLogQuery, toggleTag } from "./logQuery";

describe("parseLogQuery", () => {
  it("splits tags, filters and free text", () => {
    expect(parseLogQuery("#Detect #roboflow level:Warning image:cat.jpg stage:detect no match")).toEqual({
      tags: ["#detect", "#roboflow"],
      level: "warning",
      image: "cat.jpg",
      stage: "detect",
      text: "no match",
    });
  });

  it("keeps a lone # as text and ignores repeated tags", () => {
    const filter = parseLogQuery("# #a #a");
    expect(filter.tags).toEqual(["#a"]);
    expect(filter.text).toBe("#");
  });

  it("round-trips through formatLogQuery", () => {
    const query = "#import level:error image:a.jpg boom";
    expect(formatLogQuery(parseLogQuery(query))).toBe(query);
  });
});

describe("toggleTag", () => {
  it("adds then removes a tag and keeps the other words", () => {
    const added = toggleTag("level:warning text", "#detect");
    expect(added).toBe("#detect level:warning text");
    expect(toggleTag(added, "#detect")).toBe("level:warning text");
  });
});
