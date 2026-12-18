"""Turn the WOD-E2E val tfrecords into the extracted root the wod_e2e harness reads.

    python tools/benchmarks/wod_e2e/prepare.py index   --pb <protos> --records <val tfrecords dir> --index <index dir>
    python tools/benchmarks/wod_e2e/prepare.py extract --pb <protos> --records <val tfrecords dir> --index <index dir> \\
        --clusters <val_sequence_name_to_scenario_cluster.json> --out <dataset root>

`<protos>` is a directory holding Python modules compiled from Waymo's protos
(waymo-open-dataset at 99a4cb3) and from wod_slim.proto beside this file; see
docs/benchmarks/wod_e2e.md for the two protoc commands. Neither step needs
TensorFlow: a tfrecord is read as length / CRC / payload / CRC.

**index** writes one JSON line per frame (file, byte offset, segment, frame
number, number of rater paths), and for each rater-scored frame its past,
future and rater paths. It parses only the fields in wod_slim.proto, so it skips
the JPEGs: 93 files, 106,360 frames, about 35 s a file, bound by the disk.
Needed because a segment's frames are spread over all 93 files.

**extract** writes, for every scored segment whose frames 0.5, 1.0 and 1.5 s
earlier exist, the eight camera JPEGs of those four frames and one meta.json:

    <out>/<segment>/meta.json
    <out>/<segment>/<frame>/<CAMERA>.jpg

On the 2025-04-21 val release that is 477 of the 478 scored segments (one has
no frame 1.5 s back), 15,264 JPEGs, 4.1 GB: the harness's sample_list.csv.
Both steps write through a temporary name, so an interrupted run can be rerun.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
from collections import defaultdict

CAMS = {
    1: "FRONT",
    2: "FRONT_LEFT",
    3: "FRONT_RIGHT",
    4: "SIDE_LEFT",
    5: "SIDE_RIGHT",
    6: "REAR_LEFT",
    7: "REAR",
    8: "REAR_RIGHT",
}
#: Frames before the scored one that a sample needs, at 10 Hz: the harness's HISTORY_OFFSETS.
OFFSETS = (0, 5, 10, 15)
STATE_FIELDS = ("pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "accel_x", "accel_y")


def records(path: str, start: int = 0):
    """(offset, payload) for every record of a tfrecord file. CRCs are not checked."""
    with open(path, "rb") as fh:
        fh.seek(start)
        while True:
            offset = fh.tell()
            header = fh.read(12)
            if len(header) < 12:
                return
            (length,) = struct.unpack("<Q", header[:8])
            payload = fh.read(length)
            fh.read(4)
            yield offset, payload


def read_at(fh, offset: int) -> bytes:
    fh.seek(offset)
    (length,) = struct.unpack("<Q", fh.read(12)[:8])
    return fh.read(length)


def _states(t) -> dict:
    return {k: list(getattr(t, k)) for k in STATE_FIELDS}


def _write(path: str, text: str | bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb" if isinstance(text, bytes) else "w") as out:
        out.write(text)
    os.replace(tmp, path)


def index(args) -> None:
    import wod_slim_pb2 as slim

    os.makedirs(args.index, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(args.records, "val_*.tfrecord-*"))):
        out = os.path.join(args.index, os.path.basename(path) + ".jsonl")
        if os.path.exists(out):
            continue
        lines = []
        for offset, payload in records(path):
            m = slim.SE2ED()
            m.ParseFromString(payload)
            segment, frame = m.frame.context.name.rsplit("-", 1)
            # A frame without labels still has three paths, empty, scored -1.
            raters = [
                {"score": t.preference_score, **_states(t)} for t in m.preference_trajectories if len(t.pos_x)
            ]
            rec = {
                "file": os.path.basename(path),
                "off": offset,
                "seg": segment,
                "idx": int(frame),
                "intent": m.intent,
                "n_rater": len(raters),
            }
            if raters:
                rec.update(raters=raters, past=_states(m.past_states), future=_states(m.future_states))
            lines.append(json.dumps(rec))
        _write(out, "\n".join(lines) + "\n")
        print("indexed", os.path.basename(path), flush=True)


def extract(args) -> None:
    from waymo_open_dataset.protos import end_to_end_driving_data_pb2 as pb

    clusters = json.load(open(args.clusters))
    frames, scored = {}, {}
    for path in sorted(glob.glob(os.path.join(args.index, "*.jsonl"))):
        for line in open(path):
            r = json.loads(line)
            frames[(r["seg"], r["idx"])] = r
            if r["n_rater"]:
                scored.setdefault(r["seg"], r)  # one segment has two scored frames; the first is kept
    wanted = defaultdict(list)  # tfrecord -> [(offset, segment, frame)]
    for segment, r in sorted(scored.items()):
        keys = [(segment, r["idx"] - k) for k in OFFSETS]
        if not all(k in frames for k in keys):
            print("skipped, history missing:", segment, flush=True)
            continue
        for key in keys:
            wanted[frames[key]["file"]].append((frames[key]["off"], *key))
    for name in sorted(wanted):
        with open(os.path.join(args.records, name), "rb") as fh:
            for offset, segment, frame in sorted(wanted[name]):
                m = pb.E2EDFrame()
                m.ParseFromString(read_at(fh, offset))
                directory = os.path.join(args.out, segment, str(frame))
                os.makedirs(directory, exist_ok=True)
                for image in m.frame.images:
                    _write(os.path.join(directory, CAMS[image.name] + ".jpg"), image.image)
                if frame != scored[segment]["idx"]:
                    continue
                s = scored[segment]
                meta = {
                    "segment": segment,
                    "scored_idx": frame,
                    "history_idx": [frame - k for k in OFFSETS],
                    "intent": s["intent"],
                    "scenario_cluster": clusters.get(segment, {}).get("scenario_cluster"),
                    "calibration": {
                        CAMS[c.name]: {
                            "width": c.width,
                            "height": c.height,
                            "intrinsic": list(c.intrinsic),
                            "extrinsic": list(c.extrinsic.transform),
                        }
                        for c in m.frame.context.camera_calibrations
                    },
                    "past": s["past"],
                    "future": s["future"],
                    "raters": s["raters"],
                }
                _write(os.path.join(args.out, segment, "meta.json"), json.dumps(meta))
        print("extracted from", name, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("index", "extract"))
    parser.add_argument("--pb", required=True, help="directory of compiled Waymo and wod_slim protos")
    parser.add_argument("--records", required=True, help="directory holding the val_*.tfrecord-* files")
    parser.add_argument("--index", required=True, help="index directory: written by index, read by extract")
    parser.add_argument("--clusters", help="val_sequence_name_to_scenario_cluster.json (extract)")
    parser.add_argument("--out", help="the dataset root to extract into (extract)")
    args = parser.parse_args()
    sys.path.insert(0, args.pb)
    if args.step == "index":
        index(args)
    else:
        if not args.clusters or not args.out:
            parser.error("extract needs --clusters and --out")
        extract(args)


if __name__ == "__main__":
    main()
