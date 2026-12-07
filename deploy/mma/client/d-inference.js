import { analyzeEtternaFromText } from "../ett/calc.js";
import { runSunnyEstimatorFromText } from "../estimator/sunnyEstimator.js";
import { FRAMES, CHANNELS, chartAtRate, parseDChart, dWindows } from "./d-chart.js";

const ortDir = new URL("../estimator/companella/ort/", import.meta.url);
const assets = new URL("../../reform-data/", import.meta.url);

async function readModel(details) {
    const response = await fetch(new URL(details.path, assets));
    if (!response.ok) throw new Error("The DCR model could not be loaded. Reinstall the overlay package.");
    const bytes = await response.arrayBuffer();
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    const hex = Array.from(hash, byte => byte.toString(16).padStart(2, "0")).join("");
    if (hex !== details.sha256) throw new Error("The DCR model checksum does not match.");
    return new Uint8Array(bytes);
}

export async function calculateDcr(text, rate, models, parameters) {
    const rendered = chartAtRate(text, rate);
    const chart = parseDChart(rendered);
    const { values } = await analyzeEtternaFromText(rendered, {etternaVersion: "0.72.3"});
    const sunny = runSunnyEstimatorFromText(rendered, {speedRate: 1}).star;
    const ort = await import(new URL("ort.wasm.min.mjs", ortDir));
    ort.env.wasm.numThreads = 1;
    const options = {executionProviders: ["wasm"], graphOptimizationLevel: "disabled"};
    const encoder = await ort.InferenceSession.create(await readModel(models.window), options);
    let rank;
    try {
        const sum = new Float64Array(512);
        for (const { x, validFrames } of dWindows(chart)) {
            const inputs = {
                chart_window: new ort.Tensor("float32", x, [1, CHANNELS, FRAMES]),
                valid_frames: new ort.Tensor("int64", BigInt64Array.of(BigInt(validFrames)), [1]),
            };
            const { window_vector } = await encoder.run(inputs);
            const weight = Math.ceil(validFrames / 2);
            for (let i = 0; i < sum.length; i++) sum[i] += window_vector.data[i] * weight;
            window_vector.dispose();
        }
        const norm = Math.max(1e-12, Math.hypot(...sum));
        const vector = Float32Array.from(sum, value => value / norm);
        rank = await ort.InferenceSession.create(await readModel(models.rank), options);
        const { d } = await rank.run({chart_vector: new ort.Tensor("float32", vector, [1, 512])});
        const features = [d.data[0], values.Overall, sunny, chart.logNotes, chart.od, chart.logLength];
        d.dispose();
        if (!features.every(Number.isFinite)) throw new Error("This chart did not produce a valid difficulty.");
        return features.reduce((score, x, i) =>
            score + Math.fround((x - parameters.mu[i]) / parameters.sd[i]) * Math.fround(parameters.w[i]), 0);
    } finally {
        await Promise.all([encoder.release(), rank?.release()]);
    }
}
