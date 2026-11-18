# Changelog

## 3.0.0 (2026-11-18)

First release from this repository. Earlier versions were passed around as a single file
without a version number.

### Added

- **Fair mode**, the default: per GPU, a user has one job in the queue at a time, or several
  jobs that declare their time (`run -t`, `$GPULOCK_TIME`) within a budget of 20 minutes.
  Further jobs wait in the user's backlog and join the queue by themselves, in order.
- **Exclusive mode** for long or urgent work: automatic for a job that declares or uses more
  than the budget, and `gpulock exclusive` for a batch. Every user is told.
- **Notices**: `gpulock notices [--new | --wait] [--reader NAME] [--hook]`; waiting and running
  jobs print new notices in their output.
- **Long-run reminder**: after 30 minutes of holding a GPU, and every 30 minutes after that,
  the owner is reminded to check the job, with its recent CPU use and VRAM.
- `status` shows the mode, the declared time and the hold time of every job, the backlog and
  the exclusive windows; `status --json` gives the same as data.
- A job that starts to wait is told how many jobs and how much declared time are ahead.
- `history` shows the mode of every run and the time spent in the backlog.
- Node policy in `<lock dir>/config.json`: `budget`, `check_after`, `exclusive_max`,
  `overflow`.
- `--version`; durations such as `1h30m`.
- Tests (`make check`) and a two-user test (`tests/two_users.sh`).

### Changed

- TERM / HUP while a job waits in the backlog or in the queue ends it cleanly (exit code
  128 + signal) and removes it from the queue.
- History records keep layout version 2 and gain the fields `est`, `mode`, `backlog_wait` and
  `ver`. `lock_wait` still counts from the submission to the lock, backlog included.

### Compatibility

- The GPU locks are unchanged, so users of older versions and of plain `flock` still exclude
  everyone else. They are not held to the budget and do not see notices.
