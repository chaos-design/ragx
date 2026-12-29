import { readdirSync, readFileSync } from "node:fs";
import { access, copyFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import type { Plugin } from "vite";
import { defineConfig } from "vite";

// This config lives in site/, so the site root is the directory containing it.
const siteDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(siteDir, "..");
const docsDir = path.join(repoRoot, "docs");

// Expose every docs/**/*.md file as Record<key, rawMarkdown> through a virtual
// module, so the site renders the documentation at build time and stays fully
// self-contained (no runtime fetch of the repo). Chinese docs live in docs/,
// English translations in docs/en/ under the same relative keys.
function docsModule(): Plugin {
  const virtualId = "virtual:ragx-docs";
  const resolvedId = `\0${virtualId}`;
  const enDir = path.join(docsDir, "en");

  function collectMarkdown(dir: string, prefix: string, out: Map<string, string>) {
    let entries;
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (full === enDir) continue; // English docs are collected separately.
        collectMarkdown(full, `${prefix}${entry.name}/`, out);
      } else if (entry.isFile() && entry.name.endsWith(".md")) {
        const key = `${prefix}${entry.name}`.replace(/\.md$/, "");
        out.set(key, readFileSync(full, "utf8"));
      }
    }
  }

  return {
    name: "ragx-site-docs",
    enforce: "pre",
    resolveId(id) {
      if (id === virtualId) return resolvedId;
      return null;
    },
    load(id) {
      if (id !== resolvedId) return null;
      const zh = new Map<string, string>();
      collectMarkdown(docsDir, "", zh);
      const en = new Map<string, string>();
      collectMarkdown(enDir, "", en);
      const toObj = (m: Map<string, string>) => {
        const obj: Record<string, string> = {};
        for (const [k, v] of m) obj[k] = v;
        return obj;
      };
      return `export const docsByLang = ${JSON.stringify({ zh: toObj(zh), en: toObj(en) })};`;
    },
  };
}

// The self-contained artifacts live inside docs/. Copy each into the build
// output after Vite has written the bundle.
function copyArtifacts(): Plugin {
  let outDir = "dist";
  const artifactSrcs = [
    path.join(docsDir, "interview-bank.html"),
    path.join(docsDir, "rag-lab.html"),
  ];
  return {
    name: "ragx-site-copy-artifacts",
    apply: "build",
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir);
    },
    async closeBundle() {
      await mkdir(outDir, { recursive: true });
      for (const src of artifactSrcs) {
        try {
          await access(src);
          await copyFile(src, path.join(outDir, path.basename(src)));
        } catch {
          // Absent artifact is not fatal for the docs build.
        }
      }
    },
  };
}

export default defineConfig({
  // The Vite root is the site/ directory itself (index.html, src/ live here).
  root: siteDir,
  // Relative base so the built site works from a Vercel root or a nested
  // directory without a server rewrite; hash routing needs no rewrite either.
  base: "./",
  plugins: [react(), docsModule(), copyArtifacts()],
  server: {
    host: "127.0.0.1",
    port: 5175,
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
