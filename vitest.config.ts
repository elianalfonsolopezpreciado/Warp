import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    testTimeout: 20000,
    hookTimeout: 20000,
    // GPU device is a shared singleton; run serially to avoid contention.
    pool: "forks",
    poolOptions: { forks: { singleFork: true } },
  },
});
