#!/usr/bin/env node
// export_sunny_curves.mjs -- per-chart Sunny star + public graph + prefix stars.
//
// Usage:
//   node scripts/export_sunny_curves.mjs <manifest.jsonl> <repo-root> <out.jsonl> [prefix_grid_ms] [prefix_limit]
//
// manifest lines: {"chart_id": 123, "osu_path": "data/osu_cache/123.osu"}
// out lines:      {"chart_id":..., "star":..., "times":[...], "values":[...],
//                  "prefix_t":[...], "prefix_star":[...]}
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [manifestPath, repoRoot, outPath, gridArg, limitArg, skipArg] = process.argv.slice(2);
if (!manifestPath || !repoRoot || !outPath) {
  console.error("usage: export_sunny_curves.mjs <manifest.jsonl> <repo-root> <out.jsonl> [grid_ms] [prefix_limit]");
  process.exit(2);
}
const grid = Number(gridArg || 3000);
const limit = Number(limitArg || 0);
const skip = Number(skipArg || 0);

const algoPath = path.join(
  repoRoot,
  "external/osumania_map_analyser/ManiaMapAnalyser by Leo_Black/js/rework/sunnyAlgorithm.js",
);
const { calculate } = await import(pathToFileURL(algoPath).href);

function hitObjectBounds(osuText) {
  const lines = osuText.split(/\r?\n/);
  let inObj = false;
  let tmin = Infinity, tmax = -Infinity, count = 0;
  for (const line of lines) {
    const s = line.trim();
    if (s.startsWith("[")) { inObj = s === "[HitObjects]"; continue; }
    if (!inObj || !s || s.startsWith("//")) continue;
    const f = s.split(",");
    if (f.length < 4) continue;
    const t = Number(f[2]);
    if (!Number.isFinite(t)) continue;
    tmin = Math.min(tmin, t);
    tmax = Math.max(tmax, t);
    count += 1;
  }
  return { tmin, tmax, count };
}

function truncate(osuText, tMs) {
  const lines = osuText.split(/\r?\n/);
  let inObj = false;
  const out = [];
  for (const line of lines) {
    const s = line.trim();
    if (s.startsWith("[")) {
      inObj = s === "[HitObjects]";
      out.push(line);
      continue;
    }
    if (!inObj || !s || s.startsWith("//")) { out.push(line); continue; }
    const f = s.split(",");
    if (f.length < 4) { out.push(line); continue; }
    const t = Number(f[2]);
    if (!(t < tMs)) continue;
    const type = Number(f[3]);
    if ((type & 128) && f.length >= 6) {
      const end = Number(f[5]);
      if (Number.isFinite(end) && end > tMs) f[5] = String(Math.floor(tMs));
    }
    out.push(f.join(","));
  }
  return out.join("\n");
}

const lines = fs.readFileSync(manifestPath, "utf8").split("\n");
const out = fs.createWriteStream(outPath);
let done = 0, ok = 0, seen = 0;
const t0 = Date.now();
for (const line of lines) {
  if (!line.trim()) continue;
  let rec;
  try { rec = JSON.parse(line); } catch (e) { console.error("bad json:", e.message); continue; }
  seen += 1;
  if (seen <= skip) continue;
  done += 1;
  if (limit && done > limit) break;
  try {
    const osuPath = path.isAbsolute(rec.osu_path) ? rec.osu_path : path.join(repoRoot, rec.osu_path);
    const text = fs.readFileSync(osuPath, "utf8");
    const res = calculate(text, 1.0, null, null, { withGraph: true });
    const star = Number(res.star);
    const times = res.graph?.times || [];
    const values = (res.graph?.values || []).map((v) => Number(Number(v).toFixed(4)));
    const { tmax, count } = hitObjectBounds(text);
    const prefix_t = [], prefix_star = [];
    const tEnd = Number.isFinite(tmax) ? Math.min(tmax, 600000) : 0;
    const nS = count <= 3000 ? Math.max(0, Math.min(200, Math.ceil((tEnd - grid) / grid))) : 0;
    if (nS > 0) {
      for (let k = 0; k < nS; k++) {
        const t = grid + k * grid;
        const s2 = calculate(truncate(text, t), 1.0, null, null, {});
        const v = Array.isArray(s2) ? Number(s2[0]) : Number(s2.star);
        prefix_t.push(t);
        prefix_star.push(Number.isFinite(v) && v > 0 ? Number(v.toFixed(4)) : null);
      }
    }
    out.write(JSON.stringify({ chart_id: rec.chart_id, star, times, values, prefix_t, prefix_star }) + "\n");
    ok += 1;
  } catch (e) {
    out.write(JSON.stringify({ chart_id: rec.chart_id, error: String(e && e.message || e) }) + "\n");
  }
  if (done % 50 === 0) {
    const rate = done / Math.max(1e-9, (Date.now() - t0) / 1000);
    console.error("[sunny] " + done + " charts " + rate.toFixed(1) + "/s ok=" + ok);
  }
}
out.end();
console.error("[sunny] done " + ok + "/" + done + " in " + ((Date.now() - t0) / 1000).toFixed(0) + "s");