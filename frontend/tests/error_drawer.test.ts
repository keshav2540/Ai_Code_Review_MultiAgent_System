import assert from "node:assert/strict";
import test from "node:test";
import { checkBackendHealth, streamReview } from "../src/api.ts";
import type { ReviewConfig, ReviewError } from "../src/types.ts";

const sampleConfig: ReviewConfig = {
  mode: "pr_review",
  repo: "example/sample-repo",
  prNumber: "1",
  dryRun: true,
  branch: "",
  targetPath: "",
  ignoreGlobs: "",
  maxFiles: "",
  includeReviewbotYml: true,
  includeContributingMd: true,
  tokenBudget: 6000,
  enabledAgents: ["security"],
  selectedFiles: null,
};

test("backend-unreachable produces structured CORS_OR_BACKEND_UNREACHABLE error for ErrorDrawer", async () => {
  const unreachableUrl = "http://127.0.0.1:59999";
  const online = await checkBackendHealth(unreachableUrl);
  assert.equal(online, false);

  let capturedError: ReviewError | null = null;
  await streamReview(unreachableUrl, "", sampleConfig, {
    onStep: () => {
      assert.fail("Did not expect step event when backend is unreachable");
    },
    onResult: () => {
      assert.fail("Did not expect result event when backend is unreachable");
    },
    onError: (err) => {
      capturedError = err;
    },
  });

  assert.ok(capturedError !== null);
  assert.equal(capturedError.code, "CORS_OR_BACKEND_UNREACHABLE");
  assert.equal(capturedError.stage, "network");
  assert.equal(capturedError.severity, "error");
  assert.equal(capturedError.retryable, true);
  assert.match(capturedError.suggested_fix, /uvicorn\.exe app\.main:app/);
  assert.match(capturedError.suggested_fix, /CORS_ALLOWED_ORIGINS/);
});
