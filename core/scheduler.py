"""SQLite job scheduler for batch bracket fusion.

Each bracket becomes a row in `jobs`. Every status change is committed
immediately and recorded in `runs`, so after a crash the database shows exactly
what happened and when. On launch, jobs left 'running' by a crashed run are
reset to 'pending' and processed along with everything else still pending.

Assumes one scheduler process at a time (no lock file, by design: a stale lock
after a crash would block the recovery this module exists for).

Tiled fusion (stopgap until processing/lumamerge.py exists): Mertens' weight maps
and pyramids, not the decoded frames, are the memory peak, so large images are
fused in overlapping tiles and feathered back together. Frames are still decoded
whole, so their memory is not reduced; disk-backed frames (np.memmap) would cut
that too and are left as future work. --compare-tiling fuses one bracket both
ways, each in a fresh process, and records peak memory for the two runs.

Usage:
    python -m core.scheduler [input_dir output_dir] [--db data/estatelens.db]
                             [--half-size] [--no-align] [--clahe-clip 2.0] [--saturation 1.25]
                             [--tile-size 2048] [--overlap 256]
                             [--no-sky] [--no-web] [--tone-sync] [--retry-failed] [--history]
                             [--compare-tiling]

Web export: by default each job also saves output_dir/web/<name>_web.jpg through
DataShield (at most 2048 px, metadata from the normal exposure, GPS removed);
a summary is stored in jobs.web_result.

Sky replacement: by default each job ends with AeroSwap's pipeline step (the
same function the desktop app uses). Real sky becomes a clear blue sky and the
untouched output is kept as *_nosky.jpg; the decision is stored in jobs.sky_result.
"""

import argparse
import json
import multiprocessing
import queue
import sqlite3
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from core.prototype import (CLAHE_CLIP, JPEG_ONLY_WARNING, JPEG_QUALITY, SATURATION, brightness,
                            enhance, find_frames, group_brackets, is_jpeg_only, merge_exposures, prepare_frames,
                            read_bias, read_exif, read_shot)
from core.image_io import existing_extra
from core.memory_guard import GUIDE_FACTOR, OVERLAP, TILED_NOTE, choose_tile_size
from core.truevertical import crop_photo, cut_words, line_picture, straighten

DEFAULT_DB = Path("data/estatelens.db")
MEMORY_SAMPLE_SECONDS = 0.02
# Tile edge in pixels; 0 disables tiling. An image that fits in one tile is fused whole.
TILE_SIZE = 2048
# Zero lets the memory guard choose. An explicit CLI tile size limits the tile edge.
DEFAULT_JOB_TILE_SIZE = 0

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    bracket_files  TEXT NOT NULL UNIQUE,   -- JSON list of absolute paths, dark to bright
    status         TEXT NOT NULL CHECK (status IN ('pending', 'running', 'complete', 'failed')),
    output_path    TEXT NOT NULL,          -- planned at creation; the file exists only once 'complete'
    created_at     TEXT NOT NULL,
    settings       TEXT NOT NULL,          -- JSON: half_size, align, clahe_clip, saturation, tile_size, overlap, replace_sky
    error          TEXT,
    wall_seconds   REAL,
    peak_memory_mb REAL,
    sky_result     TEXT,                   -- 'replaced', or why AeroSwap left the sky; NULL if not run
    web_result     TEXT,                   -- DataShield web export summary; NULL if not run
    memory_note    TEXT,                   -- set when memory pressure required tiled fusion
    tone_result    TEXT,                   -- ToneSync outcome when run with --tone-sync; NULL otherwise
    warnings       TEXT                    -- alignment, lens or exposure warnings for the user; NULL if none
);
CREATE TABLE IF NOT EXISTS runs (
    run_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id     INTEGER NOT NULL REFERENCES jobs (job_id),
    old_status TEXT,                        -- NULL when the job is created
    new_status TEXT NOT NULL,
    timestamp  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_benchmarks (
    bench_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    bracket_files      TEXT NOT NULL,       -- JSON list, same format as jobs.bracket_files
    mode               TEXT NOT NULL CHECK (mode IN ('whole', 'tiled')),
    tile_size          INTEGER NOT NULL,
    overlap            INTEGER NOT NULL,
    tiles              INTEGER,             -- 1 for whole-image fusion
    width              INTEGER,
    height             INTEGER,
    baseline_memory_mb REAL,                -- RSS after imports, before fusion
    peak_memory_mb     REAL,                -- peak RSS: understates need once Windows starts paging
    peak_commit_mb     REAL,                -- peak private bytes: the real requirement
    wall_seconds       REAL,
    error              TEXT,
    timestamp          TEXT NOT NULL
);
"""


def now():
    return datetime.now().isoformat(sep=" ", timespec="milliseconds")


def connect(db_path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    # CREATE TABLE IF NOT EXISTS leaves older databases without later columns.
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(memory_benchmarks)")}
    if "peak_commit_mb" not in columns:
        conn.execute("ALTER TABLE memory_benchmarks ADD COLUMN peak_commit_mb REAL")
    job_columns = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)")}
    for column in ("sky_result", "web_result", "memory_note", "tone_result", "warnings"):
        if column not in job_columns:
            conn.execute(f"ALTER TABLE jobs ADD COLUMN {column} TEXT")
    return conn


def set_status(conn, job_id, new_status, **fields):
    """Change a job's status and log the transition, in one transaction."""
    with conn:
        transition(conn, job_id, new_status, **fields)


def transition(conn, job_id, new_status, **fields):
    """Log a transition inside the caller's transaction, e.g. when resetting a whole shoot."""
    old_status = conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()["status"]
    columns = ", ".join(f"{name} = ?" for name in ["status", *fields])
    conn.execute(f"UPDATE jobs SET {columns} WHERE job_id = ?", (new_status, *fields.values(), job_id))
    conn.execute("INSERT INTO runs (job_id, old_status, new_status, timestamp) VALUES (?, ?, ?, ?)",
                 (job_id, old_status, new_status, now()))


# Desktop jobs need the desktop settings and shoot-wide finishing step.
CLI_JOB = "json_extract(settings, '$.desktop_run') IS NULL"


def recover_interrupted(conn):
    """A job still 'running' at launch can only mean the last run crashed mid-job."""
    rows = conn.execute(f"SELECT job_id FROM jobs WHERE status = 'running' AND {CLI_JOB}").fetchall()
    for row in rows:
        set_status(conn, row["job_id"], "pending")
    if rows:
        print(f"recovered {len(rows)} interrupted job(s): {', '.join(str(r['job_id']) for r in rows)}")


def retry_failed(conn):
    rows = conn.execute(f"SELECT job_id FROM jobs WHERE status = 'failed' AND {CLI_JOB}").fetchall()
    for row in rows:
        set_status(conn, row["job_id"], "pending", error=None)
    print(f"requeued {len(rows)} failed job(s)")


def enqueue_folder(conn, input_dir, output_dir, settings, frames_per_bracket=3):
    frames = find_frames(input_dir)
    if not frames:
        print(f"no RAW or TIFF files in {input_dir}")
        return
    brackets, warnings = group_brackets(frames, frames_per_bracket)
    for w in warnings:
        print(f"WARNING: {w}")

    added = skipped = 0
    for bracket in brackets:
        if is_jpeg_only(bracket):
            print(f"WARNING: {bracket[0]['path'].name}...: {JPEG_ONLY_WARNING}")
        if all(brightness(f) is not None for f in bracket):
            bracket = sorted(bracket, key=brightness)
        files = json.dumps([str(f["path"].resolve()) for f in bracket])
        output_path = output_dir.resolve() / f"{bracket[0]['path'].stem}_fused.jpg"
        with conn:
            # Check first rather than INSERT OR IGNORE: an ignored insert still
            # consumes an AUTOINCREMENT id, leaving gaps in job_id.
            if conn.execute("SELECT 1 FROM jobs WHERE bracket_files = ?", (files,)).fetchone():
                skipped += 1
                continue
            cur = conn.execute(
                "INSERT INTO jobs (bracket_files, status, output_path, created_at, settings) "
                "VALUES (?, 'pending', ?, ?, ?)",
                (files, str(output_path), now(), json.dumps(settings)))
            conn.execute("INSERT INTO runs (job_id, old_status, new_status, timestamp) VALUES (?, NULL, 'pending', ?)",
                         (cur.lastrowid, now()))
            added += 1
    print(f"queued {added} new job(s), skipped {skipped} already in the database")


class PeakMemory:
    """Track the highest process memory while the `with` block runs.

    psutil only reports current memory, and Windows' own peak counter covers the
    whole process lifetime, so a background thread samples every 20 ms instead.
    Both counters include OpenCV's C++ buffers, which Python's tracemalloc cannot see.

    Two counters, because they diverge under memory pressure:
    - RSS (working set) is what sits in RAM. When RAM runs short Windows pages
      memory out to the pagefile, so RSS under-reports what the job needs.
    - Commit (private bytes) is what the process has allocated, in RAM or paged
      out. This is the real memory requirement. Falls back to RSS off Windows.
    """

    def __enter__(self):
        self._process = psutil.Process()
        self.peak = self.peak_commit = 0
        self._update()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _update(self):
        info = self._process.memory_info()
        self.peak = max(self.peak, info.rss)
        self.peak_commit = max(self.peak_commit, getattr(info, "private", info.rss))

    def _sample(self):
        while not self._stop.wait(MEMORY_SAMPLE_SECONDS):
            self._update()

    def __exit__(self, *exc_info):
        self._stop.set()
        self._thread.join()
        self._update()

    @property
    def peak_mb(self):
        return self.peak / 2**20

    @property
    def peak_commit_mb(self):
        return self.peak_commit / 2**20


def frame_from_path(path):
    """Rebuild the frame dict that prototype.find_frames produces."""
    timestamp, exposure, f_number, iso = read_exif(path)
    return {"path": path, "timestamp": timestamp, "exposure": exposure, "f_number": f_number, "iso": iso,
            "bias": read_bias(path), "lens": read_shot(path)[1]}


def tile_starts(length, tile_size, overlap):
    """Tile start offsets along one axis. Neighbours overlap by at least `overlap`;
    the last tile is pushed back to end flush with the image, so its overlap can be larger."""
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    return list(range(0, length - tile_size, stride)) + [length - tile_size]


def feather(length, start, stop, overlap):
    """1-D weights for a tile covering [start, stop): raised-cosine ramps on sides
    that have a neighbour, flat 1 on sides at the image edge."""
    weights = np.ones(stop - start, np.float32)
    ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(overlap) + 0.5) / overlap)).astype(np.float32)
    if start > 0:
        weights[:overlap] = ramp
    if stop < length:
        weights[-overlap:] = np.minimum(weights[-overlap:], ramp[::-1])
    return weights


def guide_crop(guide, x, y, tile_w, tile_h, small_w, small_h, width, height):
    """Resample the region of `guide` under a tile onto the tile's small (small_w x small_h) grid.

    Pixel centres are mapped exactly, so the crop lines up with cv2.resize of the
    tile even though tile edges rarely fall on whole guide pixels.
    """
    gh, gw = guide.shape[:2]
    sx, sy = tile_w / small_w * gw / width, tile_h / small_h * gh / height
    ox = (x + 0.5 * tile_w / small_w) * gw / width - 0.5
    oy = (y + 0.5 * tile_h / small_h) * gh / height - 0.5
    matrix = np.float32([[sx, 0, ox], [0, sy, oy]])
    return cv2.warpAffine(guide, matrix, (small_w, small_h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def mertens(images, tile_size, overlap, guide_factor=GUIDE_FACTOR):
    """Mertens fusion, tile by tile when the image is larger than one tile.

    Returns (fused float32 image, number of tiles). Each fused tile has its low
    frequencies swapped for those of a downscaled whole-image fusion (the guide),
    so all tiles agree on overall tone. It is then weighted by its feather mask and
    accumulated; dividing by the summed weights makes overlaps a smooth blend
    however the tiles happen to line up.
    """
    height, width = images[0].shape[:2]
    merge = cv2.createMergeMertens()
    if tile_size == 0 or (height <= tile_size and width <= tile_size):
        return merge.process(images), 1

    small = [cv2.resize(img, None, fx=1 / guide_factor, fy=1 / guide_factor, interpolation=cv2.INTER_AREA)
             for img in images]
    guide = merge.process(small)
    del small

    accum = np.zeros((height, width, 3), np.float32)
    weight_sum = np.zeros((height, width), np.float32)
    ys, xs = tile_starts(height, tile_size, overlap), tile_starts(width, tile_size, overlap)
    for y in ys:
        y_end = min(y + tile_size, height)
        wy = feather(height, y, y_end, overlap)
        for x in xs:
            x_end = min(x + tile_size, width)
            weight = np.outer(wy, feather(width, x, x_end, overlap))
            # Contiguous copies: OpenCV rejects or silently copies strided views anyway.
            tiles = [np.ascontiguousarray(img[y:y_end, x:x_end]) for img in images]
            fused = merge.process(tiles)
            del tiles  # only this tile's data lives beyond this point, and not for long
            tile_w, tile_h = x_end - x, y_end - y
            small_w, small_h = -(-tile_w // guide_factor), -(-tile_h // guide_factor)  # ceil
            fused_small = cv2.resize(fused, (small_w, small_h), interpolation=cv2.INTER_AREA)
            correction = guide_crop(guide, x, y, tile_w, tile_h, small_w, small_h, width, height) - fused_small
            # Cubic keeps the 8x-upsampled correction smooth (linear has slope kinks every 8 px).
            fused += cv2.resize(correction, (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
            accum[y:y_end, x:x_end] += fused * weight[:, :, None]
            weight_sum[y:y_end, x:x_end] += weight
            del fused
    accum /= weight_sum[:, :, None]
    return accum, len(ys) * len(xs)


def fuse_tiled_to_image(bracket, half_size, do_align, tile_size, overlap=OVERLAP, *,
                        do_perspective=True, warnings=None, progress=None, preview=None, angle=None, info=None,
                        crop=None):
    """Shared desktop and IronCore path. Only Mertens runs in overlapping tiles.
    `preview`, `angle`, `info` and `crop` are as in prototype.fuse_to_image()."""
    info = {} if info is None else info
    do_perspective = do_perspective or angle is not None
    images = prepare_frames(bracket, half_size, do_align, warnings, progress, info)
    height, width = images[0].shape[:2]
    if progress:
        progress("merge", "running", f"fusing in {tile_size} px tiles")
    lines_from = line_picture(images) if do_perspective else None
    tiles = 0

    def merge(frames):
        nonlocal tiles
        fused, tiles = mertens(frames, tile_size, overlap)
        return fused

    fused = merge_exposures(images, info, merge)
    del images
    out = np.clip(fused * 255, 0, 255).astype(np.uint8)
    del fused
    if progress:
        progress("merge", "done", f"{tiles} tiles merged")
    if preview:
        preview("merge", out)
    note = None
    if do_perspective or cut_words(crop):
        if progress:
            progress("straighten", "running", "")
        if do_perspective:
            out, note = straighten(out, info.get("focal_px"), lines_from, angle, info)
        out, note = crop_photo(out, note, crop)
        if preview and (note.startswith("perspective") or cut_words(crop)):
            preview("straighten", out)
    if progress:
        progress("straighten", "done" if note else "skipped", note or "off")
    return out, note, (width, height), tiles


def fuse_bracket_tiled(bracket, out_path, half_size, do_align, clahe_clip, saturation, tile_size, overlap,
                       replace_sky=False, web_export=False, warnings=None):
    """prototype.fuse_bracket with tiled Mertens; every other step is the same and runs on the whole image.

    Alignment, perspective and CLAHE are global operations, so they must never run
    per tile. With replace_sky, AeroSwap's pipeline step runs next, then with
    web_export DataShield's web export (same functions as the desktop app). Both
    are off by default so memory benchmarks measure fusion alone.
    Returns (perspective note, (width, height), number of tiles, sky result or None,
    web export note or None).
    Stopgap: keep in step with prototype.fuse_bracket until lumamerge replaces both.
    """
    if len(bracket) == 1:
        from processing.quality_gate import check_image
        from processing.single_image import prepare_single

        path = bracket[0]["path"]
        quality = check_image(path)
        if quality["verdict"] == "reject":
            raise ValueError(", ".join(quality["reasons"]))
        if warnings is not None:
            warnings.extend(quality["reasons"])
        out, note = prepare_single(path, half_size)
        height, width = out.shape[:2]
        tiles = 0
    else:
        out, note, (width, height), tiles = fuse_tiled_to_image(
            bracket, half_size, do_align, tile_size, overlap, warnings=warnings)
    if replace_sky:
        from processing import aeroswap  # imported here: torch is slow to load and benchmarks don't need it
        # Asked before contrast and colour, like the desktop app, so they can't change the answer.
        exterior = aeroswap.scene_verdict(cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    out = enhance(out, clahe_clip, saturation)
    if not cv2.imwrite(str(out_path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                       [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
        raise OSError(f"could not write {out_path}")
    sky = web = None
    if replace_sky:
        result = aeroswap.sky_step(out, out_path, exterior, quality=JPEG_QUALITY)
        sky = "replaced" if result.applied else result.reason
        if result.applied:
            out = result.image
    if web_export:
        from processing import datashield
        # Metadata comes from the bracket's normal exposure (the middle of the dark-to-bright list).
        exported = datashield.web_step(out, bracket[len(bracket) // 2]["path"], out_path)
        web = datashield.web_note(exported)
    return note, (width, height), tiles, sky, web


def utf8_output():
    """Print in UTF-8 even when output goes to a file or a pipe, where Windows picks an older
    encoding that has no "⚠" and stops the job with an error."""
    for stream in (sys.stdout, sys.stderr):
        if (getattr(stream, "encoding", None) or "").lower().replace("-", "") != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def run_job(conn, job):
    job_id = job["job_id"]
    files = [Path(p) for p in json.loads(job["bracket_files"])]
    settings = json.loads(job["settings"])
    output_path = Path(job["output_path"])
    print(f"[job {job_id}] running: {' '.join(p.name for p in files)}")
    set_status(conn, job_id, "running")

    # KeyboardInterrupt or a hard crash is deliberately not caught: the job stays
    # 'running' and the next launch recovers it.
    start = time.perf_counter()
    memory = PeakMemory()
    try:
        missing = [p.name for p in files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"missing file(s): {', '.join(missing)}")
        bracket = [frame_from_path(p) for p in files]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        half_size = settings["half_size"]
        overlap = settings.get("overlap", OVERLAP)
        tile_size = settings.get("tile_size", 0)
        automatic = choose_tile_size(bracket, half_size, overlap=overlap)
        memory_note = TILED_NOTE if automatic else None
        if automatic:
            tile_size = min(tile_size or automatic, automatic)
        if memory_note:
            print(f"[job {job_id}] {memory_note}")
        warnings = []
        with memory:
            # Jobs queued before sky replacement existed have no replace_sky setting: run them as queued.
            # Likewise for replace_sky and web_export: older jobs run without those steps.
            _, _, tiles, sky, web = fuse_bracket_tiled(
                bracket, output_path, half_size, settings["align"],
                settings["clahe_clip"], settings["saturation"],
                tile_size, overlap,
                replace_sky=settings.get("replace_sky", False), web_export=settings.get("web_export", False),
                warnings=warnings)
            if not settings.get("replace_sky", False):
                from processing.aeroswap import remove_stale_nosky
                remove_stale_nosky(output_path)
            if not settings.get("web_export", False):
                from processing.datashield import remove_web
                remove_web(output_path)
            from processing.tonesync import remove_untoned
            remove_untoned(output_path)   # output rewritten: an old _untoned copy is stale
    except Exception as e:
        wall = time.perf_counter() - start
        peak = memory.peak_mb if hasattr(memory, "peak") else None
        set_status(conn, job_id, "failed", error=str(e), wall_seconds=wall, peak_memory_mb=peak)
        print(f"[job {job_id}] FAILED after {wall:.1f}s: {e}")
        return

    wall = time.perf_counter() - start
    set_status(conn, job_id, "complete", error=None, wall_seconds=wall, peak_memory_mb=memory.peak_mb,
               sky_result=sky, web_result=web, memory_note=memory_note,
               warnings="; ".join(warnings) or None)
    for warning in warnings:
        print(f"[job {job_id}] WARNING: {warning}")
    print(f"[job {job_id}] complete -> {output_path.name} "
          f"({wall:.1f}s, peak {memory.peak_mb:.0f} MB, {tiles} tile(s)"
          f"{'' if sky is None else ', sky ' + sky}{'' if web is None else ', ' + web})")


def process_pending(conn):
    while True:
        job = conn.execute(f"SELECT * FROM jobs WHERE status = 'pending' AND {CLI_JOB} "
                           "ORDER BY job_id LIMIT 1").fetchone()
        if job is None:
            break
        run_job(conn, job)


def benchmark_child(files, out_path, settings, tile_size, results):
    """Runs in a fresh process, so the memory peaks belong to this one fusion alone."""
    try:
        bracket = [frame_from_path(Path(p)) for p in files]
        baseline = psutil.Process().memory_info().rss / 2**20
        start = time.perf_counter()
        with PeakMemory() as memory:
            _, (width, height), tiles, _sky, _web = fuse_bracket_tiled(
                bracket, out_path, settings["half_size"], settings["align"],
                settings["clahe_clip"], settings["saturation"], tile_size, settings["overlap"])
        results.put({"tiles": tiles, "width": width, "height": height, "baseline_memory_mb": baseline,
                     "peak_memory_mb": memory.peak_mb, "peak_commit_mb": memory.peak_commit_mb,
                     "wall_seconds": time.perf_counter() - start})
    except Exception as e:
        results.put({"error": str(e)})


def compare_tiling(conn, input_dir, output_dir, settings):
    """Fuse the folder's first bracket whole and tiled, and record peak memory for both."""
    frames = find_frames(input_dir)
    brackets, _ = group_brackets(frames) if frames else ([], [])
    if not brackets:
        print(f"no complete bracket in {input_dir}")
        return
    bracket = brackets[0]
    if all(brightness(f) is not None for f in bracket):
        bracket = sorted(bracket, key=brightness)
    files = [str(f["path"].resolve()) for f in bracket]
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = bracket[0]["path"].stem
    print(f"comparing memory on: {' '.join(Path(p).name for p in files)}")

    context = multiprocessing.get_context("spawn")
    outputs = {}
    for mode, tile_size in (("whole", 0), ("tiled", settings["tile_size"])):
        out_path = output_dir / f"{stem}_{mode}.jpg"
        results = context.Queue()
        child = context.Process(target=benchmark_child, args=(files, str(out_path), settings, tile_size, results))
        child.start()
        child.join()
        try:
            result = results.get(timeout=5)
        except queue.Empty:
            # Killed without reporting, e.g. the OS ended it for running out of memory.
            result = {"error": f"process exited with code {child.exitcode} without a result"}
        with conn:
            conn.execute(
                "INSERT INTO memory_benchmarks (bracket_files, mode, tile_size, overlap, tiles, width, height, "
                "baseline_memory_mb, peak_memory_mb, peak_commit_mb, wall_seconds, error, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (json.dumps(files), mode, tile_size, settings["overlap"], result.get("tiles"), result.get("width"),
                 result.get("height"), result.get("baseline_memory_mb"), result.get("peak_memory_mb"),
                 result.get("peak_commit_mb"), result.get("wall_seconds"), result.get("error"), now()))
        if "error" in result:
            print(f"  {mode:<5} FAILED: {result['error']}")
            continue
        outputs[mode] = out_path
        print(f"  {mode:<5} {result['width']}x{result['height']}, {result['tiles']} tile(s): "
              f"peak commit {result['peak_commit_mb']:.0f} MB, peak RSS {result['peak_memory_mb']:.0f} MB, "
              f"{result['wall_seconds']:.1f}s -> {out_path.name}")

    if len(outputs) == 2:
        # Both are 8-bit JPEGs, so compression noise alone gives a difference of about 1.
        whole, tiled = (cv2.imread(str(outputs[m])).astype(np.int16) for m in ("whole", "tiled"))
        if whole.shape != tiled.shape:
            # Straightening ran on slightly different fused images and cropped them differently.
            print(f"  whole vs tiled: sizes differ ({whole.shape[1]}x{whole.shape[0]} vs "
                  f"{tiled.shape[1]}x{tiled.shape[0]}); straightening decided differently, no pixel comparison")
            return
        diff = np.abs(whole - tiled)
        print(f"  whole vs tiled pixel difference: mean {diff.mean():.2f}, "
              f"99th percentile {np.percentile(diff, 99):.0f}, max {diff.max()} (0-255)")


def tone_sync_completed(conn, web_export):
    """Whole-shoot ToneSync over the database's completed jobs (interiors and exteriors separately).

    The group comes from SceneSense, as in the desktop app. Each job's outcome is stored
    in jobs.tone_result.
    """
    from processing import tonesync
    from processing.scenesense import is_exterior

    items, restored = [], set()
    for row in conn.execute("SELECT job_id, bracket_files, output_path FROM jobs "
                            f"WHERE status = 'complete' AND {CLI_JOB} ORDER BY job_id"):
        out = Path(row["output_path"])
        # A second run starts again from the version before tone matching, never on top of it.
        untoned = existing_extra(tonesync.untoned_path(out))
        if untoned.exists():
            untoned.replace(out)
            restored.add(row["job_id"])
        image = cv2.imread(str(out), cv2.IMREAD_COLOR)
        if image is None:
            continue
        files = json.loads(row["bracket_files"])
        exterior, confidence = is_exterior(image, db_path=None)
        items.append({"name": f"job{row['job_id']}", "job_id": row["job_id"], "out_path": out,
                      "source_path": Path(files[len(files) // 2]),
                      "group": tonesync.scene_group(exterior, confidence)})
        del image
    if not items:
        print("tone sync: no completed outputs")
        return
    outcome = tonesync.tone_step(items, web_export=web_export)
    if web_export:
        from processing import datashield
        for item in items:     # restored but not corrected this time: its web copy shows the old tone
            if item["job_id"] in restored and outcome[item["name"]][0] != "corrected":
                rgb = cv2.cvtColor(cv2.imread(str(item["out_path"])), cv2.COLOR_BGR2RGB)
                datashield.web_step(rgb, item["source_path"], item["out_path"])
    with conn:
        for item in items:
            note = tonesync.short_note(*outcome[item["name"]])
            conn.execute("UPDATE jobs SET tone_result = ? WHERE job_id = ?", (note, item["job_id"]))
            print(f"[job {item['job_id']}] {note}")


def print_history(conn):
    print("jobs:")
    for r in conn.execute("SELECT job_id, status, wall_seconds, peak_memory_mb, error, sky_result, web_result "
                          "FROM jobs ORDER BY job_id"):
        stats = f"{r['wall_seconds']:.1f}s, {r['peak_memory_mb']:.0f} MB" if r["wall_seconds"] is not None else ""
        sky = f"sky: {r['sky_result']}" if r["sky_result"] else ""
        web = r["web_result"] or ""
        print(f"  {r['job_id']:>4}  {r['status']:<9} {stats}  {sky}  {web}  {r['error'] or ''}".rstrip())
    print("runs:")
    for r in conn.execute("SELECT timestamp, job_id, old_status, new_status FROM runs ORDER BY run_id"):
        print(f"  {r['timestamp']}  job {r['job_id']:>4}  {r['old_status'] or '(new)':<9} -> {r['new_status']}")
    print("memory benchmarks:")
    for r in conn.execute("SELECT * FROM memory_benchmarks ORDER BY bench_id"):
        name = Path(json.loads(r["bracket_files"])[0]).name
        if r["error"]:
            print(f"  {r['timestamp']}  {name}  {r['mode']:<5} FAILED: {r['error']}")
        else:
            print(f"  {r['timestamp']}  {name}  {r['mode']:<5} {r['width']}x{r['height']}  "
                  f"tile {r['tile_size']}/{r['overlap']}, {r['tiles']} tile(s)  "
                  f"commit {r['peak_commit_mb'] or 0:.0f} MB  RSS {r['peak_memory_mb']:.0f} MB  "
                  f"{r['wall_seconds']:.1f}s")


def main():
    utf8_output()
    parser = argparse.ArgumentParser(description="Queue and run bracket-fusion jobs from SQLite.")
    parser.add_argument("input_dir", type=Path, nargs="?", help="folder to queue (omit to only resume)")
    parser.add_argument("output_dir", type=Path, nargs="?")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--half-size", action="store_true")
    parser.add_argument("--no-align", action="store_true")
    parser.add_argument("--clahe-clip", type=float, default=CLAHE_CLIP)
    parser.add_argument("--saturation", type=float, default=SATURATION)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_JOB_TILE_SIZE,
                        help="maximum tile edge in pixels, or 0 to tile only when memory is low")
    parser.add_argument("--overlap", type=int, default=OVERLAP, help=f"tile overlap in pixels (default {OVERLAP})")
    parser.add_argument("--no-sky", action="store_true",
                        help="don't replace skies (by default AeroSwap replaces real sky with a clear blue "
                             "sky and keeps the untouched output as *_nosky.jpg)")
    parser.add_argument("--no-web", action="store_true",
                        help="don't save web copies (by default DataShield writes output_dir/web/*_web.jpg: "
                             "at most 2048 px, camera metadata copied, GPS removed)")
    parser.add_argument("--tone-sync", action="store_true",
                        help="after processing, match tone across all completed outputs (interiors and "
                             "exteriors separately); versions before are kept as *_untoned.jpg")
    parser.add_argument("--frames-per-bracket", type=int, default=3,
                        help="shots per bracket for files WITHOUT EXIF timestamps (they carry no bracket "
                             "boundaries); ignored when timestamps exist (default 3)")
    parser.add_argument("--retry-failed", action="store_true", help="requeue failed jobs")
    parser.add_argument("--history", action="store_true", help="print jobs and status transitions, then exit")
    parser.add_argument("--compare-tiling", action="store_true",
                        help="fuse the first bracket in input_dir whole and tiled, record peak memory, then exit")
    args = parser.parse_args()
    if (args.input_dir is None) != (args.output_dir is None):
        parser.error("give both input_dir and output_dir, or neither")
    if args.input_dir is not None and not args.input_dir.is_dir():
        parser.error(f"{args.input_dir} is not a folder")
    if args.clahe_clip < 0 or args.saturation < 0:
        parser.error("--clahe-clip and --saturation must not be negative")
    if args.frames_per_bracket < 2:
        parser.error("--frames-per-bracket must be at least 2")
    if args.overlap < 1:
        parser.error("--overlap must be at least 1")
    if args.tile_size != 0 and args.tile_size < 2 * args.overlap:
        # Otherwise a tile's two feather ramps would overlap each other.
        parser.error("--tile-size must be 0 or at least twice --overlap")
    if args.compare_tiling and args.input_dir is None:
        parser.error("--compare-tiling needs input_dir and output_dir")
    if args.compare_tiling and args.tile_size == 0:
        args.tile_size = TILE_SIZE   # the benchmark compares whole with tiled, so it needs a tile size

    conn = connect(args.db)
    if args.history:
        print_history(conn)
        return

    settings = {"half_size": args.half_size, "align": not args.no_align,
                "clahe_clip": args.clahe_clip, "saturation": args.saturation,
                "tile_size": args.tile_size, "overlap": args.overlap, "replace_sky": not args.no_sky,
                "web_export": not args.no_web}
    if args.compare_tiling:
        compare_tiling(conn, args.input_dir, args.output_dir, settings)
        return

    recover_interrupted(conn)
    if args.retry_failed:
        retry_failed(conn)
    if args.input_dir is not None:
        enqueue_folder(conn, args.input_dir, args.output_dir, settings, args.frames_per_bracket)
    process_pending(conn)
    if args.tone_sync:
        tone_sync_completed(conn, web_export=not args.no_web)

    counts = dict(conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())
    print("database: " + ", ".join(f"{counts.get(s, 0)} {s}" for s in ("complete", "failed", "pending", "running")))


if __name__ == "__main__":
    main()
