import pluginJs from "@eslint/js";
import pluginPrettierRecommended from "eslint-plugin-prettier/recommended";
import globals from "globals";
import tseslint from "typescript-eslint";

/** @type {import('eslint').Linter.Config[]} */
export default [
    // 1. Target all JS/TS files
    { files: ["**/*.{js,mjs,cjs,ts}"] },

    // 2. Define environments and type-aware parser options
    {
        languageOptions: {
            globals: { ...globals.node, ...globals.browser },
            parserOptions: {
                projectService: true,
                tsconfigRootDir: import.meta.dirname,
            },
        },
    },

    // 3. Base JS & TypeScript rules
    pluginJs.configs.recommended,
    ...tseslint.configs.recommended,

    // 4. Prettier integration (must be last to override formatting rules)
    pluginPrettierRecommended,

    // 5. Strictness overrides (aligned with @specs-feup/onnx-flow-template)
    {
        rules: {
            "@typescript-eslint/consistent-type-imports": "error",
            "@typescript-eslint/ban-ts-comment": [
                "error",
                {
                    "ts-expect-error": "allow-with-description",
                    "ts-ignore": true,
                    "ts-nocheck": true,
                    "ts-check": false,
                },
            ],
            "@typescript-eslint/no-explicit-any": "error",
            "@typescript-eslint/explicit-module-boundary-types": "error",
            "prettier/prettier": "error",
            "@typescript-eslint/no-unnecessary-condition": "error",
            "@typescript-eslint/strict-boolean-expressions": "error",
            "@typescript-eslint/no-unused-vars": [
                "error",
                {
                    argsIgnorePattern: "^_",
                    varsIgnorePattern: "^_",
                    caughtErrorsIgnorePattern: "^_",
                },
            ],
            "@typescript-eslint/no-namespace": "off",
            "@typescript-eslint/no-empty-object-type": "off",
        },
    },
    {
        ignores: ["dist/", "out/", "atlas/", "web/", "node_modules/", "coverage/", "*.min.js"],
    },
];
