import { ApiError, api, buildUrl } from "./client";
import { stubFetch } from "../testing/utils";

describe("api client", () => {
  it("sends the X-AnnotationFlow header and parses JSON", async () => {
    const calls = stubFetch({ "/api/v1/health": { ok: true } });
    await expect(api.get("/health")).resolves.toEqual({ ok: true });
    const headers = calls[0]?.init.headers as Record<string, string>;
    expect(headers["X-AnnotationFlow"]).toBe("1");
  });

  it("turns the error envelope into ApiError", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ error: { code: "import_in_use", message: "Used by a job", details: { jobs: 1 } } }), { status: 409 })),
    );
    const error = await api.delete("/imports/x").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 409, code: "import_in_use", message: "Used by a job" });
  });

  it("repeats array query values and skips empty ones", () => {
    expect(buildUrl("/jobs/j/logs", { tag: ["#a", "#b"], q: "", page: 2, level: undefined })).toBe("/api/v1/jobs/j/logs?tag=%23a&tag=%23b&page=2");
  });
});
