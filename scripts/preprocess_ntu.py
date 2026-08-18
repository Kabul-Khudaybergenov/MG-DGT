"""Convert the raw NTU RGB+D 60/120 ``.skeleton`` files into a training archive.

The raw release stores one plain-text file per sequence, named
``SsssCcccPpppRrrrAaaa.skeleton``, where ``sss`` is the camera setup, ``ccc``
the camera, ``ppp`` the performer, ``rrr`` the replication, and ``aaa`` the
action class.  Each file lists, for every frame, the bodies detected in it and
the 25 joints of each body.

This script parses those files, keeps the ``--max-bodies`` most active bodies of
each sequence, and writes the tensor and the metadata that
``mgdgt.datasets.NTUSkeletonDataset`` expects.  Centring and resampling are *not*
applied here; they belong to the model pipeline and are done on the fly, so that
``T`` and the centre joint can be varied without rebuilding the archive.

Usage
-----
    python scripts/preprocess_ntu.py \
        --raw-dir  /data/nturgbd_raw/nturgb+d_skeletons \
        --out      data/ntu60.npz \
        --ignore-file data/NTU_RGBD_samples_with_missing_skeletons.txt

For NTU RGB+D 120, pass both skeleton directories and write a directory archive,
which is memory-mapped at training time:

    python scripts/preprocess_ntu.py \
        --raw-dir /data/nturgb+d_skeletons /data/nturgb+d_skeletons120 \
        --out data/ntu120 --dtype float16
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

NUM_JOINTS = 25
FILENAME_RE = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})", re.IGNORECASE)


def parse_skeleton_file(path: Path, num_joints: int = NUM_JOINTS) -> Dict[str, np.ndarray]:
    """Parse one ``.skeleton`` file into ``{body_id: (L, N, 3)}`` trajectories.

    Frames in which a body is absent are left as zeros, so every trajectory has
    the same length as the sequence.
    """
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        tokens = f.read().split("\n")

    pos = 0

    def take() -> str:
        nonlocal pos
        while pos < len(tokens) and not tokens[pos].strip():
            pos += 1
        if pos >= len(tokens):
            raise ValueError(f"unexpected end of file in {path.name}")
        line = tokens[pos].strip()
        pos += 1
        return line

    num_frames = int(take())
    bodies: Dict[str, np.ndarray] = {}

    for t in range(num_frames):
        num_bodies = int(take())
        for _ in range(num_bodies):
            info = take().split()
            body_id = info[0]
            joint_count = int(take())
            coords = np.zeros((num_joints, 3), dtype=np.float32)
            for j in range(joint_count):
                values = take().split()
                if j < num_joints:
                    coords[j] = (float(values[0]), float(values[1]), float(values[2]))
            if body_id not in bodies:
                bodies[body_id] = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
            bodies[body_id][t] = coords

    return bodies


def select_bodies(bodies: Dict[str, np.ndarray], max_bodies: int = 2) -> np.ndarray:
    """Keep the ``max_bodies`` most active bodies, ordered by decreasing motion.

    The Kinect tracker frequently emits spurious short-lived bodies.  Following
    common practice on this benchmark, activity is measured as the total spatial
    variance of a body's joint coordinates over the frames in which it appears,
    which ranks genuine performers above tracking noise.
    """
    if not bodies:
        return np.zeros((max_bodies, 1, NUM_JOINTS, 3), dtype=np.float32)

    scored: List[Tuple[float, np.ndarray]] = []
    for traj in bodies.values():
        present = np.abs(traj).sum((1, 2)) > 0
        if not present.any():
            continue
        scored.append((float(traj[present].reshape(present.sum(), -1).var(axis=0).sum()), traj))

    if not scored:
        first = next(iter(bodies.values()))
        scored = [(0.0, first)]

    scored.sort(key=lambda kv: kv[0], reverse=True)
    kept = [traj for _, traj in scored[:max_bodies]]
    length = kept[0].shape[0]
    while len(kept) < max_bodies:
        kept.append(np.zeros((length, NUM_JOINTS, 3), dtype=np.float32))
    return np.stack(kept, axis=0)


def load_ignore_list(path: Optional[str]) -> set:
    """Read the official list of samples with missing or empty skeletons."""
    if not path:
        return set()
    names = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.lower().startswith(("count", "missing")):
            names.add(line.replace(".skeleton", ""))
    return names


def collect_files(raw_dirs: Sequence[str]) -> List[Path]:
    files: List[Path] = []
    for d in raw_dirs:
        found = sorted(Path(d).glob("*.skeleton"))
        if not found:
            print(f"warning: no .skeleton files under {d}", file=sys.stderr)
        files.extend(found)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", nargs="+", required=True, help="directories of raw .skeleton files")
    ap.add_argument("--out", required=True, help=".npz file, or a directory for a memory-mapped archive")
    ap.add_argument("--ignore-file", default=None, help="list of samples with missing skeletons")
    ap.add_argument("--max-bodies", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=300, help="frames kept per sequence")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--limit", type=int, default=0, help="process only the first N files (for testing)")
    args = ap.parse_args(argv)

    files = collect_files(args.raw_dir)
    ignore = load_ignore_list(args.ignore_file)
    files = [f for f in files if f.stem not in ignore]
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit("no .skeleton files to process")

    print(f"{len(files)} sequences to process ({len(ignore)} on the ignore list)")

    out = Path(args.out)
    dtype = np.dtype(args.dtype)
    shape = (len(files), args.max_bodies, args.max_frames, NUM_JOINTS, 3)
    nbytes = int(np.prod(shape)) * dtype.itemsize
    print(f"skeleton tensor: {shape} ({nbytes / 1024**3:.1f} GB as {dtype})")

    as_dir = out.suffix.lower() != ".npz"
    if as_dir:
        out.mkdir(parents=True, exist_ok=True)
        data = np.lib.format.open_memmap(out / "data.npy", mode="w+", dtype=dtype, shape=shape)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        data = np.zeros(shape, dtype=dtype)

    length = np.zeros(len(files), dtype=np.int32)
    label = np.zeros(len(files), dtype=np.int64)
    subject = np.zeros(len(files), dtype=np.int16)
    camera = np.zeros(len(files), dtype=np.int16)
    setup = np.zeros(len(files), dtype=np.int16)
    skipped: List[str] = []

    # Unparsable sequences are dropped, so rows are written at a cursor that
    # advances only on success and the arrays stay contiguous.
    w = 0
    for i, f in enumerate(files):
        m = FILENAME_RE.search(f.stem)
        if m is None:
            skipped.append(f"{f.name}: filename does not match SsssCcccPpppRrrrAaaa")
            continue
        try:
            seq = select_bodies(parse_skeleton_file(f), args.max_bodies)
        except (ValueError, IndexError) as exc:
            skipped.append(f"{f.name}: {exc}")
            continue

        n = min(seq.shape[1], args.max_frames)
        if n == 0:
            skipped.append(f"{f.name}: no frames")
            continue

        data[w, :, :n] = seq[:, :n].astype(dtype)
        length[w] = n
        setup[w], camera[w], subject[w] = int(m.group(1)), int(m.group(2)), int(m.group(3))
        label[w] = int(m.group(5)) - 1                    # 0-based class index
        w += 1

        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(files)}")

    if w < len(files):
        print(f"dropped {len(files) - w} sequences that could not be parsed")

    meta = dict(length=length[:w], label=label[:w], subject=subject[:w],
                camera=camera[:w], setup=setup[:w])

    if as_dir:
        data.flush()
        del data
        if w < len(files):
            # Copy the used rows into a correctly sized archive, in chunks so
            # that peak memory stays bounded regardless of the dataset size.
            src = np.load(out / "data.npy", mmap_mode="r")
            dst = np.lib.format.open_memmap(
                out / "data_tmp.npy", mode="w+", dtype=dtype, shape=(w,) + shape[1:]
            )
            for s in range(0, w, 1024):
                e = min(s + 1024, w)
                dst[s:e] = src[s:e]
            dst.flush()
            del dst, src
            (out / "data.npy").unlink()
            (out / "data_tmp.npy").rename(out / "data.npy")
        np.savez(out / "meta.npz", **meta)
        print(f"wrote {out}/data.npy and {out}/meta.npz")
    else:
        np.savez(out, data=data[:w], **meta)
        print(f"wrote {out}")

    if skipped:
        log = (out if as_dir else out.parent) / "skipped.txt"
        log.write_text("\n".join(skipped), encoding="utf-8")
        print(f"{len(skipped)} files were skipped; see {log}")

    classes = int(meta["label"].max()) + 1 if meta["label"].size else 0
    print(f"{w} sequences, {classes} classes, "
          f"mean length {float(meta['length'].mean()) if w else 0:.1f} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
