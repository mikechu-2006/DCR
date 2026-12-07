#!/usr/bin/env python
"""Run the Meatball ONNX regressor on a real StepMania .sm/.ssc chart.

This copies the Meatball notebook's data_point()/inference() verbatim and is a
sanity check that the ONNX model + feature layout work on in-domain charts.
It is not part of the P4 pipeline.
"""
from __future__ import annotations

import argparse

import numpy as np
import onnxruntime as ort
import simfile
from simfile.notes import NoteData, NoteType
from simfile.timing import TimingData
from simfile.timing.engine import TimingEngine


def get_note_level_encoding(beat):
    note_levels = [1, 2, 3, 4, 6, 8]
    for i in range(len(note_levels)):
        if beat % 1 * note_levels[i] % 1 < 1e-6:
            return [j + 1 for j in range(i + 1) if note_levels[i] % note_levels[j] == 0]
    return len(note_levels) + 1


def data_point(simfileInstance, chart):
    if simfileInstance.charts[chart].stepstype != "dance-single":
        return None
    engine = TimingEngine(TimingData(simfileInstance, simfileInstance.charts[chart]))
    note_data = NoteData(simfileInstance.charts[chart])
    notes = []
    for note in note_data:
        if engine.hittable(note.beat) and note.note_type in {
                NoteType.TAP, NoteType.HOLD_HEAD, NoteType.TAIL, NoteType.ROLL_HEAD}:
            notes += [(note.beat, engine.time_at(note.beat), note.column, note.note_type)]
    if len(notes) == 0:
        return None
    data = []
    last_beat = -100000
    last_time = notes[0][1] - 0.25
    note_count = 0
    number_of_beats = len(np.unique([beat for beat, time, column, type in notes]))
    song_duration = notes[-1][1] - notes[0][1]
    ongoing_holds = np.zeros(4)
    for beat, time, column, ntype in notes:
        if beat != last_beat:
            note_count += 1
            last_beat = beat
            if len(data) > 0:
                data[-1][11 + 4:] += ongoing_holds
            data += [np.array([0] * 19, dtype=np.float32)]
            data[-1][0] = engine.bpm_at(beat) / 240
            data[-1][8] = note_count / number_of_beats
            data[-1][9] = time / song_duration
            data[-1][10] = min((time - last_time) * 4, 8)
            last_time = time
            data[-1][get_note_level_encoding(beat)] = 1
        match ntype:
            case NoteType.TAP:
                data[-1][11 + column] = 1
            case NoteType.TAIL:
                data[-1][11 + 4 + column] = 1
                ongoing_holds[column] = 0
            case NoteType.HOLD_HEAD | NoteType.ROLL_HEAD:
                data[-1][11 + column] = 1
                ongoing_holds[column] = 1
    data[-1][11 + 4:] += ongoing_holds
    return np.vstack(data).T


def inference(session, inp):
    x = inp if inp.shape[1] >= 60 else np.pad(inp, ((0, 0), (0, 60 - inp.shape[1])))
    x_new = []
    for i in range(8):
        index = int(i * (x.shape[1] - 60) / 8)
        x_new += [x[:, index:index + 60]]
    x = np.stack(x_new)[None, :].astype(np.float32)
    out = session.run(None, {session.get_inputs()[0].name: x})[0]
    return float(np.asarray(out).reshape(-1)[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sm", required=True)
    ap.add_argument("--model", default=str("external/meatball/regressor.onnx"))
    args = ap.parse_args()
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    sf = simfile.open(args.sm, strict=False)
    for i, chart in enumerate(sf.charts):
        if chart.stepstype != "dance-single":
            continue
        x = data_point(sf, i)
        if x is None:
            continue
        print(f"chart={i} difficulty={chart.difficulty} meter={chart.meter} "
              f"features={x.shape} prediction={inference(session, x):.4f}")


if __name__ == "__main__":
    main()
