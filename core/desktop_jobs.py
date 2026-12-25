"""Desktop batches in IronCore's jobs and runs tables. Connections stay with their worker."""

import json
import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from core import scheduler
from core.prototype import brightness, exposure_order


def ordered(bracket):
    if all(f.get("exposure") and brightness(f) is not None for f in bracket):
        return sorted(bracket, key=exposure_order)
    return bracket


def files_key(bracket):
    return json.dumps([str(f["path"].resolve()) for f in ordered(bracket)])


def output_path(folder, bracket):
    return folder / f"{ordered(bracket)[0]['path'].stem}_fused.jpg"


def folder_key(folder):
    return os.path.normcase(str(folder.resolve()))


@dataclass
class SavedRun:
    settings: dict
    rows: dict  # current list index -> stored job
    done: set

    @property
    def pending(self):
        return [i for i in self.rows if i not in self.done]

    @property
    def finished(self):
        """Every photo is done and its file is still there: nothing to resume."""
        needs_tone = self.settings["tone_sync"] and any(row["tone_result"] is None for row in self.rows.values())
        return not self.pending and not needs_tone

    def manual(self, i):
        """The values set by hand for photo i."""
        return json.loads(self.rows[i]["settings"]).get("manual") or {}


def lookup(folder):
    """Read only the latest desktop batch for this folder, including its completed jobs."""
    if not scheduler.DEFAULT_DB.exists():
        return []
    with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn:
        rows = conn.execute("""
            SELECT *, json_extract(settings, '$.desktop_run') AS batch FROM jobs
            WHERE json_extract(settings, '$.desktop_folder') = ?
            ORDER BY batch DESC, job_id
        """, (folder_key(folder),)).fetchall()
    if not rows:
        return []
    return [dict(row) for row in rows if row["batch"] == rows[0]["batch"]]


def match(rows, brackets):
    if not rows:
        return None
    settings = json.loads(rows[0]["settings"])
    by_key = {row["bracket_files"]: row for row in rows}
    jobs = {}
    for i, bracket in enumerate(brackets):
        row = by_key.get(files_key(bracket))
        if row:
            jobs[i] = row
    if len(jobs) != len(rows):
        return None  # the queued inputs are no longer all present
    done = {i for i, row in jobs.items() if row["status"] == "complete" and Path(row["output_path"]).is_file()}
    return SavedRun(settings, jobs, done)


def save_values(bracket, **values):
    """Add values (the manual ones, for example) to the saved settings of a photo's job, if it has one."""
    if not scheduler.DEFAULT_DB.exists():
        return
    with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn, conn:
        row = conn.execute("SELECT job_id, settings FROM jobs WHERE bracket_files = ? AND "
                           "json_extract(settings, '$.desktop_run') IS NOT NULL", (files_key(bracket),)).fetchone()
        if row:
            conn.execute("UPDATE jobs SET settings = ? WHERE job_id = ?",
                         (json.dumps(dict(json.loads(row["settings"]), **values)), row["job_id"]))


def queue(conn, brackets, indices, out_dir, options, saved=None, manual=None, batch=None):
    """Create or reset the whole batch atomically, before starting its first frame.
    `manual`: {index: values set by hand}, saved with each job. `batch`: add the photos to that run."""
    ids, manual = {}, manual or {}
    with conn:
        if saved:
            for i, row in saved.rows.items():
                ids[i] = row["job_id"]
                if i not in saved.done and row["status"] != "pending":
                    scheduler.transition(conn, ids[i], "pending", error=None, tone_result=None)
                if i not in saved.done:
                    conn.execute("UPDATE jobs SET settings = json_set(settings, '$.manual', json(?)) WHERE job_id = ?",
                                 (json.dumps(manual.get(i) or {}), ids[i]))
            return ids

        stamp = scheduler.now()
        batch = batch or stamp + "-" + uuid4().hex
        for i in indices:
            bracket = brackets[i]
            key = files_key(bracket)
            out = str(output_path(out_dir, bracket).resolve())
            settings = json.dumps(dict(options, desktop_run=batch, manual=manual.get(i) or {},
                                       desktop_folder=folder_key(bracket[0]["path"].parent)))
            row = conn.execute("SELECT job_id FROM jobs WHERE bracket_files = ?", (key,)).fetchone()
            if row:
                ids[i] = row["job_id"]
                scheduler.transition(conn, ids[i], "pending", output_path=out, settings=settings,
                                     error=None, wall_seconds=None, peak_memory_mb=None, sky_result=None,
                                     web_result=None, memory_note=None, tone_result=None, warnings=None)
            else:
                ids[i] = conn.execute(
                    "INSERT INTO jobs (bracket_files, status, output_path, created_at, settings) "
                    "VALUES (?, 'pending', ?, ?, ?)", (key, out, stamp, settings)).lastrowid
                conn.execute("INSERT INTO runs (job_id, old_status, new_status, timestamp) "
                             "VALUES (?, NULL, 'pending', ?)", (ids[i], stamp))
    return ids


def record_one(brackets, i, out_path, options, manual, result, **more):
    """Photo `i` was processed on its own: save it as done, as part of the folder's last run if there is one.
    `result`: what record_result() takes. The other photos' jobs stay as they are."""
    saved = match(lookup(brackets[i][0]["path"].parent), brackets)
    waits = saved is not None and not saved.finished        # Resume still matches the whole shoot
    with closing(scheduler.connect(scheduler.DEFAULT_DB)) as conn:
        if saved and i in saved.rows:
            job = saved.rows[i]["job_id"]
            scheduler.set_status(conn, job, "running", output_path=str(Path(out_path).resolve()), error=None)
        else:
            job = queue(conn, brackets, [i], Path(out_path).parent, options, manual={i: manual},
                        batch=saved.settings["desktop_run"] if saved else None)[i]
        record_result(conn, job, **result)
        if not waits:
            with conn:
                conn.execute("UPDATE jobs SET tone_result = 'processed on its own' WHERE job_id = ?", (job,))
    save_values(brackets[i], manual=manual, **more)


def record_result(conn, job_id, group, scene, actual_half, memory_note, warnings, error,
                  confidence=None, corrected=False, auto_angle=None, kept=""):
    """Retain the scene group for shoot-wide tone matching after an interruption.
    `kept` is why the old sky stayed, if the user should look at it."""
    row = conn.execute("SELECT settings FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    snapshot = dict(json.loads(row["settings"]), group=group, scene=scene, actual_half=actual_half,
                    confidence=confidence, corrected=corrected, auto_angle=auto_angle)
    if kept:
        snapshot["kept"] = kept
    scheduler.set_status(conn, job_id, "failed" if error else "complete", error=error,
                         settings=json.dumps(snapshot), memory_note=memory_note, warnings=warnings or None)
