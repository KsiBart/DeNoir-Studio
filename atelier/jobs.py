"""The job queue. One worker runs one job at a time: the GPU and unified memory are shared, so jobs never overlap.

A job is a dict-like record: id, kind, model, params, state, progress, outputs, error, timings.
Every change is published to subscribers (the UI's websocket) and finished jobs are appended to jobs.jsonl.
"""

import json
import re
import shutil
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config, crashlog, engines, long_video, posters, safety
from .engines import memory
from .models import BY_ID


def to_trash(path: Path) -> Path:
    """Move a file to the macOS Trash (Finder's Put Back works); returns where it went. Tests replace this."""
    from Foundation import NSURL, NSFileManager  # pyobjc, there with pywebview; only when something is trashed

    ok, url, err = NSFileManager.defaultManager().trashItemAtURL_resultingItemURL_error_(NSURL.fileURLWithPath_(str(path)), None, None)
    if not ok:
        raise OSError(f"could not move {path.name} to the Trash: {err}")
    return Path(url.path())


def friendly_error(e: BaseException) -> str:
    """What a failed job says to the user: a plain sentence, never "RuntimeError: ..." (the traceback goes to the job's
    log). Our own engines raise RuntimeError / ValueError with sentences written for people: those pass as they are."""
    text = str(e).strip().splitlines()[0][:400] if str(e).strip() else ""
    if isinstance(e, MemoryError) or "out of memory" in text.lower():
        return "Not enough memory for this job. Close other apps, or try a smaller size, fewer images or a shorter video."
    if isinstance(e, OSError) and (e.errno == 28 or "No space left" in text):
        return "The disk is full. Free some space, or choose another folder in Settings."
    if isinstance(e, FileNotFoundError):
        return f"A file this job needs is missing{f' ({Path(e.filename).name})' if e.filename else ''}. Add it again and retry."
    if isinstance(e, (RuntimeError, ValueError)) and text:
        return text
    return f"Something went wrong ({type(e).__name__}). The details are in Settings → About → Logs."


class Cancelled(Exception):
    pass


@dataclass
class Job:
    kind: str
    model: str
    params: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: str = "queued"  # queued | running | done | error | cancelled
    progress: float = 0.0
    stage: str = ""
    outputs: list[str] = field(default_factory=list)  # paths relative to config.OUTPUTS
    error: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    cancel_requested: bool = False


MAX_WORKERS = 3  # one per engine: two jobs never share an engine
MEMORY_POLL = 3  # seconds between memory checks while a job waits to load its model
MEMORY_WAIT = 600  # then the job fails instead of waiting on


def _unlink(rel: str) -> None:
    (config.OUTPUTS / rel).unlink(missing_ok=True)
    posters.remove(rel)


class Queue:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self._pending: list[str] = []
        self._deleted: set[str] = set()
        self._mine: set[str] = set()  # submitted to this copy  # deleted by this copy: dropped from jobs.jsonl when it is compacted
        self._order: dict[str, list[str]] = {}  # job id -> its outputs before its first trash(): restore() puts them back in it
        self._undo: dict[str, tuple] = {}  # trash() token -> (job id, [(index, output, path in the Trash)], the job if it went whole)
        self._using: dict[str, str] = {}  # job id -> the engine its current step runs on (avatar jobs use several)
        self._cv = threading.Condition()
        self._listeners: list = []
        self._load_history()
        self._record_lost_jobs()
        if not crashlog.shared():  # another copy running on this data folder still owns its queued and running jobs
            self.stop_unfinished(f"Stopped: {config.DISPLAY_NAME} restarted")  # left queued or running by the last run
        for n in range(MAX_WORKERS):
            threading.Thread(target=self._worker, daemon=True, name=f"job-worker-{n}").start()

    # --- public ---------------------------------------------------------------------------------------
    def submit(self, kind: str, model: str, params: dict) -> Job:
        if model not in BY_ID or BY_ID[model].kind != ("image" if kind == "avatar" else kind):  # an avatar is drawn by an image model
            raise ValueError(f"unknown {kind} model: {model}")
        p = params or {}
        if safety.blocked(p.get("prompt"), p.get("description"), *(p.get("scene_prompts") or [])):
            crashlog.log.warning("job refused by the minors safety block")
            raise ValueError(safety.REFUSAL)
        job = Job(kind=kind, model=model, params=params)
        with self._cv:
            self.jobs[job.id] = job
            self._mine.add(job.id)
            self._pending.append(job.id)
            self._append(job)  # on disk at once: a restart then shows it as stopped instead of losing it
            self._cv.notify_all()
        self._publish(job)
        return job

    def stop_unfinished(self, reason: str) -> None:
        """Every queued or running job ends as an error saying why (the app quit or restarted), so no client
        waits on a job that will never move and the history keeps it."""
        with self._cv:
            unfinished = [j for j in self.jobs.values() if j.state in ("queued", "running")
                          and (j.id in self._mine or not crashlog.shared())]  # never another copy's jobs
            self._pending.clear()
            for job in unfinished:  # images it already saved keep it in the galleries, as after a Cancel
                job.state, job.error, job.cancel_requested = "cancelled" if job.outputs else "error", reason, True
                self._finish(job)

    def cancel(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        with self._cv:
            if job.id in self._pending or (job.state == "queued" and job.id not in self._mine):
                if job.id in self._pending:  # not pending and not ours: left queued by a copy that is gone
                    self._pending.remove(job.id)
                job.state = "cancelled"
                self._finish(job)
            else:
                job.cancel_requested = True

    def delete(self, job_id: str, index: int | None = None) -> None:
        """Delete a job and its files, or only its output `index` (the job stays while it has other outputs)."""
        job = self.jobs.get(job_id)
        if not job:
            return
        if index is not None and (len(job.outputs) > 1 or job.state == "running"):  # a run still rendering keeps going
            with self._cv:  # never between a trash()'s check and its move
                if not 0 <= index < len(job.outputs):
                    return
                _unlink(job.outputs.pop(index))
                self._rewrite_history()
            self._publish(job)
            return
        if job.state in ("queued", "running"):
            self.cancel(job_id)
        with self._cv:
            if job_id in self._pending:
                self._pending.remove(job_id)
            self.jobs.pop(job_id, None)
            self._deleted.add(job_id)
        for rel in job.outputs:
            _unlink(rel)
        self._rewrite_history()
        for fn in list(self._listeners):  # other windows and phones drop it too
            fn({"id": job_id, "state": "deleted"})

    def waiting(self) -> list[str]:
        """Ids of this copy's waiting jobs in the order they will start."""
        with self._cv:
            return [i for i in self._pending if i in self.jobs]

    def reorder(self, ids: list[str]) -> list[str]:
        """Put the waiting jobs in this order. `ids` must be exactly the waiting jobs (a job may have started or been
        added meanwhile: then nothing changes and ValueError says so)."""
        with self._cv:
            if len(set(ids)) != len(ids) or set(ids) != set(self._pending):
                raise ValueError("the queue changed; reload it and try again")
            self._pending[:] = ids
            self._cv.notify_all()
            return list(ids)

    def trash(self, job_id: str, indices: list[int]) -> str:
        """Move outputs `indices` of a finished run to the Trash (recoverable, Finder's Put Back works too); the job keeps
        the others. Picking every output moves the whole run: it leaves the history until restore(). A video's poster
        goes with it. Returns an undo token for restore(), valid while this copy runs."""
        with self._cv:  # check, move and change the run in one go: a delete of one output meanwhile would shift the indices
            job = self.jobs.get(job_id)
            if not job:
                raise KeyError(job_id)
            picked = sorted(set(indices))
            if job.state in ("queued", "running"):
                raise ValueError("the run is still going; wait for it to finish")
            if not picked or picked[0] < 0 or picked[-1] >= len(job.outputs):
                raise ValueError(f"indices: some of 0..{len(job.outputs) - 1}")
            self._order.setdefault(job_id, list(job.outputs))
            moved = []  # (index, output, where it went in the Trash, where its poster went or None)
            lost = set()  # files already gone (removed in Finder): their dead entries leave the run, nothing to undo
            try:
                for i in picked:
                    if not (config.OUTPUTS / job.outputs[i]).exists():
                        lost.add(i)
                        continue
                    poster = posters.path_for(config.OUTPUTS / job.outputs[i])
                    where = to_trash(config.OUTPUTS / job.outputs[i])
                    moved.append((i, job.outputs[i], where, to_trash(poster) if poster.exists() else None))
            finally:  # what moved is out of the job even if a later file failed, and can still be undone
                gone = {m[0] for m in moved} | lost
                job.outputs = [rel for i, rel in enumerate(job.outputs) if i not in gone]
                whole = not job.outputs
                if whole:  # nothing left to show: the run leaves the history until an undo
                    self.jobs.pop(job_id, None)
                    self._deleted.add(job_id)
                token = uuid.uuid4().hex[:12]
                self._undo[token] = (job_id, moved, job if whole else None)
                self._rewrite_history()
        if whole:
            for fn in list(self._listeners):  # other windows and phones drop it too
                fn({"id": job_id, "state": "deleted"})
        else:
            self._publish(job)
        return token

    def restore(self, token: str) -> Job:
        """Undo a trash(): the files come back from the Trash to their places in the run. KeyError for an unknown or
        used token, or a run deleted since; FileNotFoundError if the Trash was emptied. What came back stays back, and
        the token then only covers the rest."""
        with self._cv:
            if token not in self._undo:
                raise KeyError(token)
            job_id, moved, whole = self._undo[token]
            # a later trash may have taken the rest of the run: its token holds the Job
            job = self.jobs.get(job_id) or whole or next((u[2] for u in self._undo.values() if u[0] == job_id and u[2]), None)
            if not job:
                raise KeyError(job_id)
            if missing := [m[1] for m in moved if not m[2].exists()]:
                raise FileNotFoundError(f"{len(missing)} file(s) are no longer in the Trash")
            try:
                for m in sorted(moved):
                    i, rel, where, poster = m
                    shutil.move(where, config.OUTPUTS / rel)
                    job.outputs.insert(min(i, len(job.outputs)), rel)
                    moved.remove(m)
                    if poster and poster.exists():
                        shutil.move(poster, posters.path_for(config.OUTPUTS / rel))
                del self._undo[token]
                rank = {rel: n for n, rel in enumerate(self._order.get(job_id, []))}  # undos in any order: the run's own order
                job.outputs.sort(key=lambda rel: rank.get(rel, len(rank)))
                if job_id not in self.jobs:  # the run comes back to the history
                    self._deleted.discard(job_id)
                    self.jobs[job_id] = job
            finally:
                self._rewrite_history()
                self._publish(job)
        return job

    def update(self, job: Job) -> None:
        """Record a change to a finished job (a favourite, a backfilled duration) and tell every window."""
        with self._cv:
            if self.jobs.get(job.id) is not job:  # deleted meanwhile: writing it would bring it back at the next start
                return
            self._append(job)
        self._publish(job)

    def listen(self, fn) -> None:
        self._listeners.append(fn)

    def unlisten(self, fn) -> None:
        self._listeners.remove(fn)

    # --- workers ------------------------------------------------------------------------------------
    def _next(self) -> Job | None:
        """The oldest waiting job that may start now (call with the lock held): fewer running than the
        parallel_jobs setting, and its engine not busy. Returns it already marked running."""
        running = [j for j in self.jobs.values() if j.state == "running"]
        if len(running) >= config.settings()["parallel_jobs"]:
            return None
        busy = {self._using.get(j.id, BY_ID[j.model].engine) for j in running}
        for job_id in list(self._pending):
            job = self.jobs.get(job_id)
            if job is None:  # deleted while waiting
                self._pending.remove(job_id)
                continue
            if BY_ID[job.model].engine not in busy:
                self._pending.remove(job_id)
                job.state, job.started = "running", time.time()
                return job
        return None

    def _busy_engines(self, but: Job) -> set[str]:
        return {self._using.get(j.id, BY_ID[j.model].engine) for j in self.jobs.values() if j.state == "running" and j is not but}

    def _worker(self):
        while True:
            with self._cv:
                while not (job := self._next()):
                    self._cv.wait(timeout=2)  # also picks up a changed parallel_jobs setting
            self._publish(job)
            crashlog.job_started(job, BY_ID[job.model])
            try:
                outputs = self._run(job)
                job.outputs = [rel for p in outputs if (config.OUTPUTS / (rel := str(p.relative_to(config.OUTPUTS)))).exists()]  # not images deleted meanwhile
                posters.add(job)  # while still running: a poll that sees done also sees params.duration (and the history line has it)
                job.finished, job.state, job.progress = time.time(), "done", 1.0  # finished first: whoever reads done reads it too
            except Cancelled:
                if job.state != "error":  # an error here: stop_unfinished ended it and recorded why
                    job.state = "cancelled"  # images finished before the cancel stay in job.outputs
            except Exception as e:
                job.state, job.error = "error", friendly_error(e)
                (config.LOGS / f"job-{job.id}.log").write_text(traceback.format_exc())
                crashlog.log.error("job %s failed", job.id, exc_info=True)
            if job.id in self._deleted:  # deleted while it ran: images it saved since go too, and it stays gone
                for rel in job.outputs:
                    _unlink(rel)
                job.finished = time.time()
                crashlog.job_finished(job)
                engines.PREVIEWS.pop(job.id, None)
            elif not (job.state == "error" and job.error and job.error.startswith("Stopped: ")):
                self._finish(job)
            with self._cv:
                self._cv.notify_all()

    def _run(self, job: Job) -> list:
        progress = lambda frac, stage="": self._progress(job, frac, stage)  # noqa: E731
        try:
            if job.kind == "avatar" or job.params.get("avatar") or job.params.get("avatars"):  # several engines in turn (avatars.py)
                from . import avatars

                def step(name, model_id, params, prog, outputs):
                    sub = Job(kind=BY_ID[model_id].kind, model=model_id, params=params, id=job.id, outputs=outputs)
                    if long_video.is_long(BY_ID[model_id], params):
                        return self._long(job, sub, prog)
                    return self._engine_run(job, name, sub, prog)

                return avatars.run(job, step, progress)
            if long_video.is_long(BY_ID[job.model], job.params):
                return self._long(job, job, progress)
            return self._engine_run(job, BY_ID[job.model].engine, job, progress)
        finally:
            self._using.pop(job.id, None)

    def _long(self, job: Job, work: Job, progress) -> list:
        """A video longer than one clip: one engine run per clip (each checks memory), joined (long_video.py)."""
        model = BY_ID[work.model]
        clip = lambda params, prog: self._engine_run(job, model.engine, Job(kind=work.kind, model=work.model, params=params, id=job.id), prog)  # noqa: E731
        return long_video.run(job, model, work.params, clip, progress)

    def _engine_run(self, job: Job, name: str, work: Job, progress) -> list:
        """Run `work` (the job, or one step of an avatar job) on engine `name`: wait for memory, then the engine's thread."""
        self._using[job.id] = name
        # shortcut: a loaded engine swapping models (Turbo, edit) frees its copy first, so it is not checked. FaceFusion is a
        # subprocess that holds nothing between runs: checked every time
        size = (engines.output_megapixels(work), engines.clip_seconds(work), bool(work.params.get("tail")),  # a long video's clip: its own length, never the whole; later clips carry a tail
                engines.output_megapixels(work, least=True))
        if memory.over_own_cap(memory.need(BY_ID[work.model], *size)) and engines.unload_idle(name, self._busy_engines(job)):
            progress(0, "Freeing memory")  # even when this engine is loaded: it may be about to load another model
            crashlog.log.info("job %s: unloaded idle models to stay under half the Mac's memory", job.id)
        if name not in engines._loaded or name == "facefusion":
            self._wait_for_memory(job, name, progress, BY_ID[work.model], *size)
        try:
            engine = engines.get(name, busy=self._busy_engines(job))
            return engines.on_own_thread(name, engine.run, work, BY_ID[work.model], progress)
        except Cancelled:
            raise
        except Exception as e:  # out of memory next to an idle model kept loaded: free it and try once more
            if not any(s in str(e).lower() for s in ("out of memory", "not enough memory")) or not engines.unload_idle(name, self._busy_engines(job)):
                raise
            crashlog.log.warning("job %s ran out of memory; freed idle models, trying again: %s", job.id, e)
            progress(0, "Freeing memory, trying again")
            engine = engines.get(name, busy=self._busy_engines(job))
            return engines.on_own_thread(name, engine.run, work, BY_ID[work.model], progress)

    def _wait_for_memory(self, job: Job, name: str, progress, model=None, megapixels: float = 0, seconds: float = 0, later: bool = False, least_mp: float = 0) -> None:
        """Before a model loads: if its peak does not fit in the memory macOS can hand out, free this copy's idle
        models, then wait (Cancel works) until it fits, or fail after MEMORY_WAIT. Runs on the worker thread."""
        model = model or BY_ID[job.model]
        need, freed = memory.need(model, megapixels, seconds, later, least_mp), False
        deadline = time.monotonic() + MEMORY_WAIT
        while text := memory.shortfall(need):
            if not freed and (freed := engines.unload_idle(name, self._busy_engines(job))):
                progress(0, "Freeing memory")
                crashlog.log.info("job %s: freed idle models for memory", job.id)
            elif time.monotonic() > deadline:
                raise RuntimeError(f"Not enough memory to load {model.name} after waiting {MEMORY_WAIT // 60} minutes. "
                                   f"{text.removeprefix('Waiting for memory · ')}. Close other apps, then try again.")
            else:
                if job.stage != text:
                    crashlog.log.info("job %s: %s", job.id, text)
                progress(0, text)
            for _ in range(int(MEMORY_POLL * 4)):  # cancel within a quarter second
                if job.cancel_requested:
                    raise Cancelled()
                time.sleep(0.25)

    def _progress(self, job: Job, frac: float, stage: str):
        if job.cancel_requested:
            raise Cancelled()
        job.progress, job.stage = max(0.0, min(1.0, frac)), stage or job.stage
        self._publish(job)

    def _finish(self, job: Job):
        job.finished = time.time()
        crashlog.job_finished(job)
        engines.PREVIEWS.pop(job.id, None)
        self._append(job)
        self._publish(job)

    def _append(self, job: Job):
        with self._cv, open(config.JOBS_FILE, "a") as f:  # workers finish in parallel; the last line of a job wins
            f.write(json.dumps(asdict(job)) + "\n")

    def _publish(self, job: Job):
        for fn in list(self._listeners):
            fn(asdict(job))

    # --- history --------------------------------------------------------------------------------------
    def _load_history(self):
        if not config.JOBS_FILE.exists():
            return
        text = config.JOBS_FILE.read_text()
        if text and not text.endswith("\n"):  # the last write was cut short by a crash: start the next record on a new line
            with open(config.JOBS_FILE, "a") as f:
                f.write("\n")
        for line in text.splitlines():
            try:
                job = Job(**json.loads(line))
            except (ValueError, TypeError):
                continue
            self.jobs[job.id] = job

    def _record_lost_jobs(self):
        """Jobs that were running when the app last died show as failed instead of vanishing."""
        for job_id, info in crashlog.lost_jobs().items():
            known = self.jobs.get(job_id)  # queued jobs are on disk already, with their prompt and settings
            if (known and known.finished) or info.get("model_id") not in BY_ID:
                continue
            job = known or Job(kind=info["kind"], model=info["model_id"], params={}, id=job_id)
            # what it saved before the crash (outputs/<day>/<id>[-n].<ext>; only the submit line is on disk): kept, as after a quit
            saved = [p for p in config.OUTPUTS.glob(f"*/{job_id}*") if re.fullmatch(rf"{job_id}(-\d+)?\.\w+", p.name)]
            saved.sort(key=lambda p: int(m.group(1)) if (m := re.search(r"-(\d+)\.", p.name)) else 0)
            job.outputs = [str(p.relative_to(config.OUTPUTS)) for p in saved]
            job.state, job.started = "cancelled" if job.outputs else "error", info.get("started")
            job.error = f"{config.DISPLAY_NAME} stopped unexpectedly while running this job. Details: Settings → About → Logs."
            self.jobs[job_id] = job
            self._finish(job)
        crashlog.mark_recorded()

    def _rewrite_history(self):
        """Compact jobs.jsonl to one line per job. Starts from the file, not only this copy's memory, so jobs another
        copy on the same data folder added since are kept; only jobs this copy deleted are dropped."""
        with self._cv:
            on_disk: dict[str, dict] = {}
            for line in config.JOBS_FILE.read_text().splitlines() if config.JOBS_FILE.exists() else []:
                try:
                    j = json.loads(line)
                    on_disk[j["id"]] = j
                except (ValueError, TypeError, KeyError):
                    continue
            for job_id in list(on_disk):
                if job_id in self._deleted:
                    del on_disk[job_id]
            on_disk.update({j.id: asdict(j) for j in self.jobs.values()})
            tmp = config.JOBS_FILE.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(j) + "\n" for j in on_disk.values()))
            tmp.replace(config.JOBS_FILE)
