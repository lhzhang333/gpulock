# Changelog

## 1.1.0 (2026-11-18)

### Added

- **Self-update**: installed as a git clone, gpulock asks its upstream for new commits before
  each `run`, `hold` and `exclusive`, fast-forwards to them, reports the update in the job's
  output (`UPDATED gpulock A -> B ...`) and goes on with the new version.
  `GPULOCK_UPDATE=notify` only reports, `off` does not ask. Local changes are never
  overwritten, and an upstream that cannot be reached does not stop the job.

## 1.0.0 (2026-11-18)

First release from this repository. Earlier versions were passed around as a single file
without a version number.

### Added

- **Fair mode**, the default: per GPU, a user has one job in the queue at a time. Further jobs
  wait in the user's backlog and join the queue by themselves, in order. `run -q N` (or
  `$GPULOCK_QUEUE`) lets N of the user's jobs queue at once.
- **Reminders** in the job's own output instead of limits: for more than 3 jobs of one user in
  the queue of a GPU, and for a job that holds a GPU for 15 minutes (with its recent CPU use
  and VRAM; `status` flags it as `LONG HOLD`).
- **Exclusive mode** (`gpulock exclusive`) for urgent work and uninterrupted series of
  measurements: the jobs of its user go first, the jobs of other users keep their place in the
  queue and are let in one at a time whenever that user has had no job for 5 minutes. It ends
  with `--end`, after 15 minutes without a job of its user, and after 4 hours in any case. Its
  user is reminded in every job's output to end it.
- `status` shows the mode and the hold time of every job, the backlog and the exclusive mode;
  `status --json` gives the same as data.
- `history` shows the mode of every run, the time spent in the backlog, and when exclusive mode
  was on.
- Node policy in `<lock dir>/config.json`: `queue_warn`, `hold_warn`, `exclusive_grace`,
  `exclusive_idle`, `exclusive_max`.
- `--version`; durations such as `1h30m`.
- Tests (`make check`) and a two-user test (`tests/two_users.sh`).

### Changed

- TERM / HUP while a job waits in the backlog or in the queue ends it cleanly (exit code
  128 + signal) and removes it from the queue.
- History records keep layout version 2 and gain the fields `mode`, `depth`, `backlog_wait` and
  `ver`. `lock_wait` still counts from the submission to the lock, backlog included, and a
  wait behind someone's exclusive mode is listed in `blocked_by`.

### Compatibility

- The GPU locks are unchanged, so users of older versions and of plain `flock` still exclude
  everyone else. The queue rules do not apply to them: they queue directly on the lock, also
  during someone's exclusive mode.
