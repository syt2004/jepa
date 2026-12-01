"""Read first-hit times directly from the logged states of each prospective natural plan."""
import sys

import h5py
import numpy as np
import pyarrow as pa

from action_bounds import dump
from alias_start import OUT, load
from data import Prefix
from log_dynamics import fetch
from task_units import FIELD, native
from time_warning_trial import within_goal


def record(task):
    dest = OUT / ("time-" + task)
    source = OUT / ("repeat-" + task)
    with np.load(source / "input.npz") as f:
        idx, eps, ref = f["idx"], f["eps"], f[FIELD[task]]
    path = next((OUT.parent.parent / "LeWM-Datasets" / task).glob("*.zst*"))
    with pa.CompressedInputStream(pa.OSFile(str(path), "rb"), "zstd") as stream:
        header = stream.read(32 << 20)
    offset = header.index(bytes.fromhex("894844460d0a1a0a"))
    indices = (idx[:, None] + np.arange(26)).ravel()
    with h5py.File(Prefix(header[offset:])) as table:
        values = fetch(path, header, offset, table, {FIELD[task]: indices})[FIELD[task]].reshape(len(idx), 26, -1)
    np.testing.assert_array_equal(values[:, 0], ref[:2*len(idx):2])
    np.testing.assert_array_equal(values[:, -1], ref[1:2*len(idx):2])
    state = native(task, values)
    success = within_goal(task, state[:, 1:], state[:, -1:])
    assert np.all(success[:, -1])
    times = np.argmax(success, axis=1) + 1
    forecast = load(dest / "forecast.json")["rows"]
    result = []
    for i, r in enumerate(forecast):
        assert r["episode"] == eps[i]
        result.append(dict(episode=r["episode"], recorded=int(times[i]), simulator=r["before"][0],
                           steps_inside=int(success[i].sum())))
    dump(dest / "recorded-time.json", result)
    print(task, sum(r["recorded"] == r["simulator"] for r in result), len(result), flush=True)


if __name__ == "__main__":
    record(sys.argv[1])
