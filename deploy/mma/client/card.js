import { readLocalScore, calculateLocalDifficulty } from "./core.js";

const jobs = new Map();
let pollTimer;
const controlURL = new URL(window.location.href);
export const isReformControls = controlURL.searchParams.get("control") === "1";
controlURL.searchParams.set("control", "1");
if (isReformControls) document.title = "DCR Reform Controls";

function elements() {
    return [document.getElementById("reform-rating"), document.getElementById("reform-title"),
        document.getElementById("reform-value"), document.getElementById("reform-calculate"),
        document.getElementById("reform-control-link"), document.getElementById("reform-trigger")];
}

export function resetReformCard() {
    clearTimeout(pollTimer);
    const [root, , , button, link, trigger] = elements();
    root.hidden = true;
    trigger.hidden = true;
    button.disabled = false;
    button.onclick = null;
    link.hidden = true;
}

export function renderReformCard(result, chart, bytes, isCurrent, refresh, canStart) {
    resetReformCard();
    if (!result || result.state === "ready") return;
    const [root, title, value, button, link, trigger] = elements();
    const setStatus = (state, heading, message) => {
        root.dataset.state = state;
        if (title.textContent !== heading) title.textContent = heading;
        if (value.textContent !== message) value.textContent = message;
    };
    root.hidden = false;
    if (result.state !== "missing") {
        setStatus("error", "Difficulty unavailable", result.error || (result.state === "unavailable"
            ? "This method has no bundled score for the current chart and rate."
            : "This chart, mod or rate is unsupported."));
        return;
    }

    const method = result.method === "CM3P_ext" ? "CM3P" : result.method;
    const chartText = chart.rate === 1 ? "this chart" : "this chart at " + chart.rate + "×";
    const prompt = "Calculate " + method + " locally for " + chartText + ".";
    setStatus("missing", "Difficulty needed", isReformControls ? prompt : "Focus the browser page to use Alt+C.");
    trigger.hidden = false;
    button.textContent = "Calculate difficulty";
    link.href = controlURL.href;
    link.hidden = isReformControls;

    const follow = pending => {
        clearTimeout(pollTimer);
        button.disabled = true;
        button.textContent = "Calculating…";
        setStatus("busy", "Calculating " + method, "Running on this computer. You can return to osu! when it finishes.");
        pending.then(() => {
            if (isCurrent()) refresh();
        }, error => {
            if (!isCurrent()) return;
            setStatus("error", "Calculation failed", error.message);
            button.disabled = false;
            button.textContent = "Retry calculation";
            scheduleLookup();
        });
    };

    const lookup = async () => {
        if (!isCurrent() || jobs.has(result.key)) return;
        if (canStart() && await readLocalScore(result) !== null) {
            if (isCurrent() && !jobs.has(result.key)) refresh();
        } else if (isCurrent() && !jobs.has(result.key)) {
            scheduleLookup();
        }
    };
    const scheduleLookup = () => {
        clearTimeout(pollTimer);
        if (result.key) pollTimer = setTimeout(lookup, 5000);
    };

    button.onclick = () => {
        if (button.disabled) return;
        if (!isCurrent()) {
            setStatus("missing", "Chart selection changed", "Wait for the current chart to load, then try again.");
            return;
        }
        if (!canStart()) {
            setStatus("missing", "Finish the current play", "Return to song select or results, then calculate the difficulty.");
            return;
        }
        const pending = calculateLocalDifficulty(result, chart, bytes).finally(() => jobs.delete(result.key));
        jobs.set(result.key, pending);
        follow(pending);
    };
    if (jobs.has(result.key)) follow(jobs.get(result.key));
    else scheduleLookup();
}

window.addEventListener("keydown", event => {
    if (event.key?.toLowerCase() !== "c" || event.defaultPrevented || event.isComposing || event.repeat
        || !event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.target?.closest?.("input, textarea, select, [contenteditable]:not([contenteditable='false'])")) return;
    const [root, , , button, , trigger] = elements();
    if (root.hidden || trigger.hidden || button.disabled) return;
    event.preventDefault();
    button.click();
});
