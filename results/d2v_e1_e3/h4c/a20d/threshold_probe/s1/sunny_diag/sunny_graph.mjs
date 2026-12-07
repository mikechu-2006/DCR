import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
const [manifestPath, repoRoot] = process.argv.slice(2);
const estimatorPath = path.join(repoRoot, "external/osumania_map_analyser/ManiaMapAnalyser by Leo_Black/js/estimator/sunnyEstimator.js");
const { runSunnyEstimatorFromText } = await import(pathToFileURL(estimatorPath).href);
for (const line of fs.readFileSync(manifestPath, "utf8").split("\n")) {
  if (!line.trim()) continue;
  const rec = JSON.parse(line);
  try {
    const text = fs.readFileSync(rec.osu_path, "utf8");
    const r = runSunnyEstimatorFromText(text, { speedRate: 1.0, withGraph: true });
    const g = r.graph || {};
    console.log(JSON.stringify({ row_id: rec.row_id, star: r.star,
      times: g.times || null, values: g.values || null }));
  } catch (e) {
    console.log(JSON.stringify({ row_id: rec.row_id, error: String(e) }));
  }
}