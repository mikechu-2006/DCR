// Frozen a20d input: 100 Hz, 16-second windows, 20 channels in checkpoint order.
export const FRAMES = 1600;
export const CHANNELS = 20;
const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const roundEven = x => {
    const i = Math.floor(x);
    return x - i === 0.5 ? i + (i % 2 !== 0 ? 1 : 0) : Math.round(x);
};
const kernel = Float32Array.from({length: 7}, (_, i) => Math.exp(-0.5 * ((i - 3) / 0.8) ** 2));

export function chartAtRate(text, rate) {
    if (rate === 1) return text;
    let section = "";
    return text.split(/\r?\n/).map(line => {
        const content = line.trim();
        if (content.startsWith("[") && content.endsWith("]")) section = content;
        else if (content && !content.startsWith("//")) {
            const row = content.split(",");
            const ms = i => String(roundEven(Number(row[i]) / rate));
            if (section === "[HitObjects]" && row.length >= 5) {
                row[2] = ms(2);
                if ((Number(row[3]) & 128) && row[5]) {
                    const [end, ...sample] = row[5].split(":");
                    row[5] = [Math.max(Number(row[2]) + 1, roundEven(Number(end) / rate)), ...sample].join(":");
                }
                return row.join(",");
            }
            if (section === "[TimingPoints]" && row.length >= 2) {
                row[0] = String(Number(row[0]) / rate);
                if (row.length < 7 || row[6].trim() === "1") row[1] = String(Number(row[1]) / rate);
                return row.join(",");
            }
            if (section === "[Events]" && (row[0] === "2" || row[0] === "Break") && row.length >= 3) {
                row[1] = ms(1);
                row[2] = ms(2);
                return row.join(",");
            }
        }
        return line;
    }).join("\n");
}

export function parseDChart(text) {
    const notes = [], timing = [], breaks = [];
    let section = "", od;
    for (const raw of text.split(/\r?\n/)) {
        const line = raw.trim();
        if (!line || line.startsWith("//")) continue;
        if (line.startsWith("[") && line.endsWith("]")) {
            section = line;
            continue;
        }
        if (section === "[Difficulty]" && line.startsWith("OverallDifficulty:")) {
            od = Number(line.split(":")[1]);
            continue;
        }
        const row = line.split(",");
        if (section === "[HitObjects]" && row.length >= 4) {
            const [x, , t, flags] = row.slice(0, 4).map(Number);
            if (![x, t, flags].every(Number.isFinite) || !(flags & 129)) continue;
            const hold = Boolean(flags & 128);
            const time = Math.trunc(t);
            const col = clip(Math.floor(x / 128), 0, 3);
            const end = hold && row[5] ? Number(row[5].split(":")[0]) : null;
            notes.push({time, col, hold, end: Number.isFinite(end) ? Math.trunc(end) : null});
        } else if (section === "[TimingPoints]" && row.length >= 2) {
            const offset = Number(row[0]), mpb = Number(row[1]);
            if (!Number.isFinite(offset) || !Number.isFinite(mpb) || Math.abs(offset) > 86400000) continue;
            const meter = clip(Math.trunc(Number(row[2])) || 4, 1, 32);
            const red = row.length < 7 ? mpb > 0 : !/^(?:0(?:\.0)?|false)$/i.test(row[6].trim());
            timing.push({offset, mpb, meter, red, kiai: Number(row[7]) & 1});
        } else if (section === "[Events]" && (row[0] === "2" || row[0] === "Break")) {
            breaks.push([Number(row[1]), Number(row[2])]);
        }
    }
    if (notes.length < 2 || !Number.isFinite(od)) throw new Error("The chart has too few notes or no Overall Difficulty.");
    notes.sort((a, b) => a.time - b.time);
    timing.sort((a, b) => a.offset - b.offset);
    breaks.sort((a, b) => a[0] - b[0]);
    let start = notes[0].time;
    const last = notes.at(-1).time;
    let active = last - start;
    for (const [left, right] of breaks) {
        const lo = Math.max(start, left), hi = Math.min(last, right);
        if (hi > lo) {
            active -= hi - lo;
            start = hi;
        }
    }
    return {notes, timing, od, logNotes: Math.log1p(notes.length), logLength: Math.log(Math.max(1, Math.floor(active / 1000)))};
}

function scrollChanges(timing, notes) {
    const durations = new Map();
    let last = notes.at(-1).end ?? notes.at(-1).time, mpb = 0;
    for (let i = timing.length - 1; i >= 0; i--) {
        const t = timing[i], offset = Math.trunc(t.offset);
        if (t.red) mpb = t.mpb;
        if (!mpb || offset > last || (!t.red && i > 0)) continue;
        durations.set(mpb, (durations.get(mpb) ?? 0) + last - (i ? offset : 0));
        last = offset;
    }
    let median = 0, duration = 0;
    for (const [beat, time] of durations) {
        if (time > duration) [median, duration] = [beat, time];
    }
    const changes = [];
    mpb = median;
    let prev = -1;
    timing.forEach((t, i) => {
        if (t.red) mpb = t.mpb;
        if (i < timing.length - 1 && timing[i + 1].offset <= t.offset) return;
        const scroll = t.red || !t.mpb ? 1 : -100 / t.mpb;
        const value = mpb ? scroll * median / mpb : scroll;
        if (value !== prev || prev === -1) changes.push({offset: Math.trunc(t.offset + 1e-5), value});
        prev = value;
    });
    return changes;
}

function pulse(x, channel, localFrame, limit) {
    for (let k = 0; k < kernel.length; k++) {
        const i = localFrame + k - 3;
        if (i < 0 || i >= FRAMES) continue;
        const at = channel * FRAMES + i;
        x[at] = Math.min(limit, x[at] + kernel[k]);
    }
}

function before(points, ms) {
    let lo = 0, hi = points.length;
    while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (points[mid].offset <= ms) lo = mid + 1;
        else hi = mid;
    }
    return lo - 1;
}

export function* dWindows({notes, timing}) {
    const events = notes.map(n => {
        const frame = roundEven(n.time / 10);
        const end = n.end === null ? null : Math.max(frame + 1, roundEven(n.end / 10));
        return {...n, frame, endFrame: end};
    }).sort((a, b) => a.frame - b.frame || a.col - b.col);
    const red = timing.filter(t => t.red && t.mpb > 0);
    const svNotes = notes.map(n => ({...n, end: n.hold
        ? (n.end > n.time && n.end < n.time + 3600000 ? n.end : n.time + 1) : null}));
    const scroll = scrollChanges(timing, svNotes);
    const count = events.reduce((max, e) => Math.max(max, (e.endFrame ?? e.frame) + 1), 0);
    if (!count) throw new Error("The chart contains no playable windows.");
    for (let start = 0; start < Math.min(count, 24 * FRAMES); start += FRAMES) {
        const x = new Float32Array(CHANNELS * FRAMES);
        for (const e of events) {
            pulse(x, e.col, e.frame - start, 4);
            if (e.endFrame !== null) {
                const lo = Math.max(0, e.frame - start), hi = Math.min(FRAMES, e.endFrame - start);
                if (lo < hi) x.fill(1, (4 + e.col) * FRAMES + lo, (4 + e.col) * FRAMES + hi);
            }
            if (e.hold) {
                const release = e.end > e.time && e.end < e.time + 3600000 ? e.end : e.time + 1;
                pulse(x, 8 + e.col, roundEven(release / 10) - start, 1);
            }
        }
        let ri = before(red, start * 10), si = before(scroll, start * 10), ti = before(timing, start * 10);
        for (let i = 0; i < FRAMES; i++) {
            const ms = (start + i) * 10;
            while (ri + 1 < red.length && red[ri + 1].offset <= ms) ri++;
            while (si + 1 < scroll.length && scroll[si + 1].offset <= ms) si++;
            while (ti + 1 < timing.length && timing[ti + 1].offset <= ms) ti++;
            const r = red[Math.max(ri, 0)];
            if (r) {
                const phase = 2 * Math.PI * (ms - r.offset) / Math.max(1e-6, r.mpb);
                x[12 * FRAMES + i] = clip(Math.log2(500 / Math.max(1e-6, r.mpb)) / 2, -1, 1);
                x[13 * FRAMES + i] = Math.sin(phase);
                x[14 * FRAMES + i] = Math.cos(phase);
                x[15 * FRAMES + i] = Math.sin(phase / r.meter);
                x[16 * FRAMES + i] = Math.cos(phase / r.meter);
            }
            const s = scroll[Math.max(si, 0)];
            if (s) x[17 * FRAMES + i] = clip(Math.log2(Math.max(s.value, 1e-3)) / 2, -1.5, 1.5);
            if (ti >= 0) x[19 * FRAMES + i] = timing[ti].kiai;
        }
        const first = before(scroll, start * 10 - 1) + 1;
        for (let i = first; i < scroll.length && scroll[i].offset < (start + FRAMES) * 10; i++) {
            const index = roundEven(scroll[i].offset / 10) - start;
            if (index >= 0 && index < FRAMES) x[18 * FRAMES + index] = 1;
        }
        yield {x, validFrames: Math.min(FRAMES, count - start)};
    }
}
