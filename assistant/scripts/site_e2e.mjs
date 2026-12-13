// End-to-end check of the real site panel (site/src/components/Assistant.tsx) against a running
// assistant API. Usage (site served on :3100, API on :8100):
//   node scripts/site_e2e.mjs [--site http://localhost:3100] [--out docs]
// Playwright is borrowed from the site's node_modules (no install in assistant/).
import { createRequire } from "node:module";
import { writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.resolve(here, "../../site/package.json"));
const { chromium } = require("playwright");

const arg = (name, def) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : def;
};
const SITE = arg("site", "http://localhost:3100");
const OUT = path.resolve(here, "..", arg("out", "docs"));

function sseEvents(body) {
  const all = body
    .split("\n\n")
    .map((b) => b.split("\n").find((l) => l.startsWith("event:")))
    .filter(Boolean)
    .map((l) => l.slice(6).trim());
  const counts = {};
  for (const e of all) counts[e] = (counts[e] || 0) + 1;
  return { sequence: all.filter((e, i) => i === 0 || e !== all[i - 1]), counts };
}

async function scenario(browser, { lang, question, viewport, shot }) {
  const ctx = await browser.newContext({ viewport, deviceScaleFactor: 2, locale: lang === "fr" ? "fr-FR" : "en-US" });
  const page = await ctx.newPage();
  const consoleErrors = [];
  page.on("console", (m) => m.type() === "error" && consoleErrors.push(m.text()));
  const streams = [];
  page.on("response", async (r) => {
    if (r.url().endsWith("/v1/ask/stream")) {
      try {
        const body = await r.text();
        streams.push({ status: r.status(), cors: r.headers()["access-control-allow-origin"], events: sseEvents(body) });
      } catch {}
    }
  });
  await page.goto(`${SITE}/${lang}/`, { waitUntil: "networkidle" });
  await page.click(".ai-fab");
  await page.waitForSelector(".ai-suggest button:not([disabled])", { timeout: 8000 });
  await page.fill("#ai-q", question);
  const t0 = Date.now();
  await page.press("#ai-q", "Enter");
  // first visible words of the answer (the "thinking" label is a .label paragraph)
  await page.waitForFunction(() => {
    const bots = document.querySelectorAll(".ai-msg.bot .text");
    const last = bots[bots.length - 1];
    return last && last.querySelector("p:not(.label), ul") && last.innerText.trim().length > 0;
  });
  const firstWordMs = Date.now() - t0;
  await page.waitForSelector(".ai-msg.bot .ai-feedback", { timeout: 30000 });
  const totalMs = Date.now() - t0;
  const res = await page.evaluate(() => {
    const bot = [...document.querySelectorAll(".ai-msg.bot")].pop();
    const text = bot.querySelector(".text").cloneNode(true);
    text.querySelectorAll(".ai-sources, .ai-actions, .ai-feedback").forEach((n) => n.remove());
    return {
      answer: text.innerText.trim(),
      sources: [...bot.querySelectorAll(".ai-sources a")].map((a) => ({ title: a.textContent, href: a.getAttribute("href") })),
      demos: [...bot.querySelectorAll(".ai-actions a")].map((a) => ({ label: a.textContent, href: a.getAttribute("href") })),
    };
  });
  await page.screenshot({ path: path.join(OUT, shot) });
  // every link shown in the panel must open an existing page of the site
  const links = [...res.sources, ...res.demos].map((l) => l.href);
  const linkStatus = {};
  for (const href of links) linkStatus[href] = (await page.request.get(new URL(href, SITE).toString())).status();
  // feedback button -> POST /v1/feedback
  const [fb] = await Promise.all([
    page.waitForResponse((r) => r.url().endsWith("/v1/feedback")),
    page.click(".ai-msg.bot .ai-feedback button:first-child"),
  ]);
  const thanks = await page.textContent(".ai-msg.bot .ai-feedback");
  await ctx.close();
  return { lang, question, viewport, firstWordMs, totalMs, ...res, linkStatus, stream: streams[0], feedback: fb.status(), thanks, consoleErrors };
}

const browser = await chromium.launch();
const results = [];
results.push(
  await scenario(browser, {
    lang: "fr",
    question: "Gregory a-t-il déjà mis un modèle en production ?",
    viewport: { width: 1280, height: 900 },
    shot: "site-panel-fr-desktop.png",
  }),
);
results.push(
  await scenario(browser, {
    lang: "en",
    question: "Show me a computer vision project.",
    viewport: { width: 390, height: 844 },
    shot: "site-panel-en-mobile.png",
  }),
);
await browser.close();
writeFileSync(path.join(OUT, "site-e2e-result.json"), JSON.stringify(results, null, 2));
console.log(JSON.stringify(results, null, 2));
