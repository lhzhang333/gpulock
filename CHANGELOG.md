# Changelog

## 2.1.0 (2026-11-27)

### Added

- **Wait limit of single-GPU jobs** (`single_wait`, 10 minutes by default, in `config.json`).
  With users who run one multi-GPU job after the other, a multi-GPU job was always in the
  queue, and a single-GPU job never started (seen: 45 minutes and counting behind 4-GPU jobs
  of 1 to 3 minutes). Now a single-GPU job steps back for multi-GPU jobs for `single_wait` at
  most: once it has waited that long in the queue, the multi-GPU jobs that joined the queue
  after it wait until it has run. A multi-GPU job that waits for its first GPU steps back for
  it; one that already holds a GPU, and those that joined the queue before the single-GPU job,
  still go first.
- While a multi-GPU job waits for such a job, the single-GPU jobs that joined the queue
  before that multi-GPU job go on too and run side by side; later ones wait for it, so it
  waits for a limited number of jobs. `"single_wait": 0` is plain first come, first served
  between single- and multi-GPU jobs.
- `status` shows the single-GPU job that a multi-GPU job waits for (`behind the single-GPU job
  of ...`, and `kept free for ..., after the single-GPU jobs that joined the queue before
  it`); `status --json` has `reserved_after` per GPU and `single_wait` in `policy`. The wait
  is listed in `blocked_by` of the history as `single-GPU job`.

### Compatibility

- The limit holds between jobs of 2.1 and later. A job of 2.0 neither gives way nor is given
  way to: towards it, both sides keep the order of 2.0.

## 2.0.0 (2026-11-26)

### Added

- **Placement**: without `-g`, gpulock picks the GPU. The job waits in one queue for all GPUs
  and takes the first one that is free (nobody holds it, waits for it, or uses it without the
  lock), the one idle longest among several. The command gets it in `$HIP_VISIBLE_DEVICES`.
  `-N N` picks N GPUs, `-g 0-3 -N 1` picks among the named ones; `hold` takes the same
  options. A user has one job in the queue for any GPU at a time (`-q` raises it).
- **Multi-GPU jobs go first**: the jobs that run on their GPUs finish, no other job starts there
  until the multi-GPU job holds all its GPUs, and the jobs that waited go on after it, in
  their order. Jobs that already wait for one of the locks step back. With `-N`, the first
  GPUs that become free are taken. A user's own single-GPU jobs do not keep their multi-GPU
  job in the backlog.
- `status` shows the queue for any GPU and the GPUs that are kept free for a multi-GPU job;
  `status --json` has `any_gpu` and per GPU `reserved`. History records gain `auto`, and a
  wait behind a multi-GPU job is listed in `blocked_by` as `multi-GPU job`.

### Changed

- `-g` is optional for `run` and `hold`. Commands that name their GPUs behave as before,
  except that they wait behind multi-GPU jobs.
- A job that gpulock places refuses a `docker exec` / `docker run` that does not pass
  `HIP_VISIBLE_DEVICES` into the container (`-e HIP_VISIBLE_DEVICES`), a command that sets a GPU
  number of its own, and a set `$CUDA_VISIBLE_DEVICES` / `$ROCR_VISIBLE_DEVICES`.
- In exclusive mode, the user's jobs without `-g` run on the GPUs of the mode, and go before the
  multi-GPU jobs of other users.

### Compatibility

- The GPU locks and the ticket layout are unchanged; tickets gain `count`, `pool` and `behind`.
  gpulock 1.x skips the tickets of jobs that 2.0 has not placed yet and does not step back for
  multi-GPU jobs, so all users of a node should update together.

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
