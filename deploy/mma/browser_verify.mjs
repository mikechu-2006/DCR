// Check the exported model against PyTorch on the same chart windows using the shipped WASM runtime.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [assets, counter] = process.argv.slice(2);
if (!assets || !counter) throw new Error("Usage: node deploy/mma/browser_verify.mjs MODEL_DIR COUNTER_DIR");
const ort = await import(pathToFileURL(resolve(counter, "js/estimator/companella/ort/ort.wasm.min.mjs")));
ort.env.wasm.numThreads = 1;

async function read(name, Type) {
    // Own the byte storage so the typed-array offset is aligned.
    const data = await readFile(resolve(assets, name));
    return new Type(Uint8Array.from(data).buffer);
}
const windows = await read("fixture-windows.f32", Float32Array);
const valid = await read("fixture-valid.i32", Int32Array);
const [expected] = await read("fixture-d.f32", Float32Array);
const settings = { executionProviders: ["wasm"], graphOptimizationLevel: "disabled" };
const features = await ort.InferenceSession.create(await read("d-window-int8.onnx", Uint8Array), settings);
const rank = await ort.InferenceSession.create(await read("d-rank.onnx", Uint8Array), settings);
const inputSize = 20 * 1600;
const chartVector = new Float32Array(512);
let actual;
try {
    for (let i = 0; i < valid.length; i++) {
        const { window_vector } = await features.run({
            chart_window: new ort.Tensor("float32", windows.subarray(i * inputSize, (i + 1) * inputSize), [1, 20, 1600]),
            valid_frames: new ort.Tensor("int64", BigInt64Array.of(BigInt(valid[i])), [1]),
        });
        const weight = Math.ceil(valid[i] / 2);
        for (let j = 0; j < chartVector.length; j++) chartVector[j] += window_vector.data[j] * weight;
        window_vector.dispose();
    }
    const norm = Math.hypot(...chartVector);
    for (let i = 0; i < chartVector.length; i++) chartVector[i] /= norm;
    const { d } = await rank.run({ chart_vector: new ort.Tensor("float32", chartVector, [1, 512]) });
    [actual] = d.data;
    d.dispose();
} finally {
    await rank.release();
    await features.release();
}
const error = Math.abs(expected - actual);
console.log({ reference: expected, wasm: actual, absoluteError: error, windows: valid.length });
assert(error <= 0.03, "The quantized model differs from PyTorch by more than 0.03 on this fixture");
