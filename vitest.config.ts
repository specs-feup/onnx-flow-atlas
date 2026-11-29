import { defineConfig, configDefaults } from "vitest/config";

export default defineConfig({
    test: {
        globals: true,
        environment: "node",
        testTimeout: 60000,
        hookTimeout: 60000,
        include: ["test/unit/**/*.test.ts", "test/integration/**/*.test.ts"],
        exclude: [...configDefaults.exclude, "out/**", "atlas/**"],
        coverage: {
            provider: "v8",
            reporter: ["text", "json", "html"],
            include: ["src/**/*.ts"],
            exclude: ["src/types.ts", "src/analyses/types.ts"],
        },
    },
});
