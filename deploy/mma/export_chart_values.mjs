/** Export 1.0× reference values using the same code and feature bytes as the counter. */
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";


const root = fileURLToPath(new URL("../../", import.meta.url));
const readJson = path => JSON.parse(readFileSync(path, "utf8"));
const hash = (algorithm, bytes) => createHash(algorithm).update(bytes).digest("hex");
const chartKey = (id, md5) => `${id}:${md5}`;
const methods = ["Sunny", "DCR", "CM3P_ext"];

function matchingOsu(chart) {
    const paths = [join(root, "data/osu_cache", `${chart.id}.osu`)];
    if (chart.anchor) {
        paths.push(join(root, chart.anchor.source_osu_path), join(root, chart.anchor.osu_path));
    }
    for (const path of paths) {
        try {
            const bytes = readFileSync(path);
            if (hash("md5", bytes) === chart.md5) return bytes;
        } catch (error) {
            if (error.code !== "ENOENT") throw error;
        }
    }
    return null;
}

async function sunnyValues(release, charts, cached) {
    const { runSunnyEstimatorFromText } = await import(pathToFileURL(join(release, "js/estimator/sunnyEstimator.js")));
    const { OsuFileParser } = await import(pathToFileURL(join(release, "js/parser/osuFileParser.js")));
    const decoder = new TextDecoder();
    return charts.map(chart => {
        const bytes = matchingOsu(chart);
        if (!bytes) return { status: "osu_unavailable" };
        try {
            const text = decoder.decode(bytes);
            if (!chart.anchor && cached.has(chartKey(chart.id, chart.md5))) {
                const header = text.split("[HitObjects]", 1)[0];
                const get = key => header.match(new RegExp(`^${key}:[ \t]*(.*)$`, "m"))?.[1]?.trim();
                return { raw: cached.get(chartKey(chart.id, chart.md5)), title: get("Title"),
                    artist: get("Artist"), version: get("Version"), status: "snapshot" };
            }
            const parser = new OsuFileParser(text);
            parser.process();
            const { Artist, Title, Version } = parser.getParsedData().metaData;
            const raw = runSunnyEstimatorFromText(text, { speedRate: 1 }, parser).star;
            return { raw, title: Title, artist: Artist, version: Version,
                status: Number.isFinite(raw) ? "ready" : "invalid_score" };
        } catch {
            return { status: "invalid_chart" };
        }
    });
}

function csvField(value) {
    const cell = String(value ?? "");
    return /[",\r\n]/.test(cell) ? '"' + cell.replaceAll('"', '""') + '"' : cell;
}

function spreadsheetText(value) {
    const cell = String(value ?? "");
    return /^\s*[=+@-]|^[\t\r]/.test(cell) ? "'" + cell : cell;
}

async function main() {
    const [releaseArg, outputArg, reformRawPath] = process.argv.slice(2);
    if (!releaseArg || !outputArg) {
        throw new Error("Usage: node deploy/mma/export_chart_values.mjs UNPACKED_COUNTER OUTPUT.csv [REFORM_RAW_SCORES.csv]");
    }
    const release = resolve(releaseArg);
    const assetDir = join(release, "reform-data");
    const manifest = readJson(join(assetDir, "manifest.json"));
    if (reformRawPath && hash("sha256", readFileSync(reformRawPath)) !== manifest.raw_scores_sha256) {
        throw new Error("Reform anchor scores do not match the installed release");
    }
    const corePath = join(release, "js/reform/core.js");
    if (hash("sha256", readFileSync(corePath)) !== manifest.client_core_sha256) {
        throw new Error("Client code does not match the release manifest");
    }
    const { rawScore, calibrate, displayDifficulty } = await import(pathToFileURL(corePath));
    const charts = new Map();
    const readAsset = ({ path, sha256 }) => {
        const bytes = readFileSync(join(assetDir, path));
        if (hash("sha256", bytes) !== sha256) throw new Error(`Incorrect release file: ${path}`);
        return bytes;
    };
    for (const method of methods.slice(1)) {
        const entry = manifest.methods[method];
        if (manifest.schema === 2) {
            const bytes = readAsset(entry.scores);
            const rowBytes = 24;
            if (bytes.length !== rowBytes * entry.count) throw new Error(`Incorrect score count for ${method}`);
            for (let offset = 0; offset < bytes.length; offset += rowBytes) {
                const id = bytes.readUInt32LE(offset);
                const md5 = bytes.toString("hex", offset + 4, offset + 20);
                const key = chartKey(id, md5);
                if (!charts.has(key)) charts.set(key, { id, md5, raw: {} });
                charts.get(key).raw[method] = bytes.readFloatLE(offset + 20);
            }
            continue;
        }
        const index = JSON.parse(readAsset(entry.index));
        if (index.length !== entry.count) throw new Error(`Incorrect index size for ${method}`);
        for (const [shardIndex, shard] of entry.shards.entries()) {
            const bytes = readAsset(shard);
            const start = shardIndex * manifest.shard_rows;
            const rows = index.slice(start, start + manifest.shard_rows);
            const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
            if (bytes.length !== rows.length * 514 * 4) throw new Error(`Incorrect shard size for ${method}`);
            rows.forEach(([id, md5], row) => {
                const key = chartKey(id, md5);
                if (!charts.has(key)) charts.set(key, { id, md5, raw: {} });
                const features = Array.from({ length: 514 }, (_, i) => view.getFloat32((row * 514 + i) * 4, true));
                charts.get(key).raw[method] = rawScore(entry.head, features);
            });
        }
    }
    const anchorRows = readJson(join(root, "data/reform/feature_id_map.json"));
    const anchors = new Map(anchorRows.map(row => [chartKey(row.feature_beatmap_id, row.checksum), row]));
    let ordered;
    if (reformRawPath) {
        // The calibration exporter emits identifier and numeric columns only.
        const [header, ...lines] = readFileSync(reformRawPath, "utf8").trim().split(/\r?\n/);
        const fields = header.replace(/^\ufeff/, "").split(",");
        const indexes = ["anchor_id", ...methods].map(key => fields.indexOf(key));
        if (indexes.includes(-1)) throw new Error("Reform anchor scores have missing columns");
        const raw = new Map(lines.map(line => {
            const values = line.split(",");
            if (values.length !== fields.length) throw new Error("Invalid Reform anchor score row");
            return [values[indexes[0]], Object.fromEntries(methods.map((method, i) =>
                [method, Number(values[indexes[i + 1]])]))];
        }));
        ordered = anchorRows.map(anchor => {
            const id = anchor.feature_beatmap_id;
            const md5 = anchor.checksum;
            const packaged = charts.get(chartKey(id, md5));
            if (!anchor.is_manual_split && !packaged) throw new Error(`Missing Reform course chart ${id}`);
            return { id, md5, raw: anchor.is_manual_split ? raw.get(anchor.anchor_id) : packaged.raw };
        });
    } else {
        ordered = [...charts.values()].sort((a, b) => a.id - b.id || a.md5.localeCompare(b.md5));
    }
    const tasks = ordered.map(({ id, md5 }) => ({ id, md5, anchor: anchors.get(chartKey(id, md5)) }));
    // Use the project's recorded Sunny signal for ordinary charts. The course
    // anchors run through the shipped estimator for exact install spot checks.
    const snapshot = reformRawPath ? "{}" : execFileSync(process.env.DCR_PYTHON || "python", ["-c", `
import json
import pandas as pd
ids = pd.read_csv("manifests/whitelist_1k.csv", usecols=["beatmap_id", "checksum"], dtype={"checksum": str})
scores = pd.read_parquet("data/processed/rank_signals_1k.parquet", columns=["beatmap_id", "sunny_star"])
rows = ids.merge(scores, on="beatmap_id", validate="one_to_one").dropna()
print(json.dumps({f"{row.beatmap_id}:{row.checksum.lower()}": row.sunny_star for row in rows.itertuples(index=False)}, allow_nan=False))
`], { cwd: root, maxBuffer: 4 * 1024 * 1024 });
    const cached = new Map(Object.entries(JSON.parse(snapshot)));
    const sources = await sunnyValues(release, tasks, cached);

    function methodCells(method, raw) {
        if (!Number.isFinite(raw)) return ["", "", "", ""];
        const calibrated = calibrate(raw, manifest.methods[method].knots);
        const shown = displayDifficulty(calibrated);
        const number = (shown.intro ? "Intro " : "") + shown.number.toFixed(2);
        return [raw, calibrated, number, shown.tierLabel];
    }

    const header = ["release_id", "client_core_sha256", "beatmap_id", "osu_md5", "rate",
        "artist", "title", "version", "reform_course", "course_target", "reference", "sunny_status",
        ...methods.flatMap(method => ["raw", "calibrated", "display", "right_label"].map(key => `${method}_${key}`))];
    const lines = [header.join(",")];
    let sunnyReady = 0;
    ordered.forEach((chart, i) => {
        const source = sources[i];
        const anchor = tasks[i].anchor;
        if (source.status === "ready") sunnyReady++;
        lines.push([
            manifest.release, manifest.client_core_sha256, anchor?.is_manual_split ? "" : chart.id, chart.md5, 1,
            ...[source.artist, source.title, source.version].map(spreadsheetText),
            anchor?.difficulty_key, anchor?.target, anchor?.is_manual_split ? "offline_marathon_split" : "in_game", source.status,
            ...methods.flatMap(method => methodCells(method, method === "Sunny" ? (source.raw ?? chart.raw.Sunny) : chart.raw[method])),
        ].map(csvField).join(","));
    });
    mkdirSync(dirname(resolve(outputArg)), { recursive: true });
    writeFileSync(outputArg, "\ufeff" + lines.join("\r\n") + "\r\n");
    console.log(`Exported ${ordered.length} charts, ${sunnyReady} with exact Sunny scores, to ${outputArg}`);
}

await main();
