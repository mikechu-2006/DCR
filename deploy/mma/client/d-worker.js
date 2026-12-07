import { calculateDcr } from "./d-inference.js";

self.onmessage = async ({ data }) => {
    try {
        const text = new TextDecoder().decode(data.bytes);
        const score = await calculateDcr(text, data.rate, data.models, data.parameters);
        self.postMessage({score});
    } catch (error) {
        self.postMessage({error: String(error?.message ?? error)});
    }
};
