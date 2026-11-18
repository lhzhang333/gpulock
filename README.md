# gpulock

Fair sharing of the GPUs of a multi-user node.

`gpulock` puts one lock on every GPU and a first-come, first-served queue in front of it. Each
user gets a fair share of that queue, long or urgent work is announced to everyone, and a job
that holds a GPU for too long makes its owner check whether it is stuck. It is a single Python
file that needs only the standard library, and it is written for nodes where most jobs are
started by coding agents.

```console
$ gpulock run -g 0 -t 10m -n "attention bench r1" -- docker exec my_ctr timeout 900 bash bench.sh
$ gpulock status
node1: 1 GPUs, locks in /var/tmp/gpu-locks; fair mode budget 20m per user, long-run check after 30m
gpu0  HELD  alice pid 4021 since 14:02:10 (3m12s) [fair, 10m declared, held 3m12s]: "attention bench r1" docker exec ...
      waits bob pid 4388 since 14:03:55 (1m27s) [fair, no declared time]: "unit tests" docker exec ...
      backlog alice pid 4410 since 14:04:01 (1m21s) [15m declared]: "attention bench r2" docker exec ...
      proc  pid 4127 81.3 GB my_ctr: python3 bench.py
```

## Install

```bash
git clone <this repository> ~/.local/share/gpulock
make -C ~/.local/share/gpulock install      # links ~/.local/bin/gpulock; update with `git pull`
```

Requirements: Linux and Python 3.8 or later. Locking and queueing work on any node. Finding the
processes on a GPU (intruder detection, `status`) reads `/sys/class/kfd`, i.e. AMD GPUs.

The repository is also an agent skill: cloned into an agent's skill directory (Claude Code:
`~/.claude/skills/gpu-lock`), [SKILL.md](SKILL.md) tells the agent how to share the GPUs.

All users of a node should run the same version. Users of an older gpulock, or of plain
`flock <lock dir>/gpu<N>.lock <command>`, still exclude everyone else correctly, but they are
not held to the fair-share budget and do not see notices.

## Sharing rules

### Fair mode (the default)

- The GPU queue is first come, first served.
- Per GPU, a user has **one job in the queue at a time**, running or waiting.
- Jobs that declare their expected GPU time (`-t`) may queue together while the user's
  declared total stays within the **budget of 20 minutes**. A running job counts for its
  declared time, or for the time it has used when that is more.
- Every further job waits in the user's own **backlog**. It keeps its place among that user's
  jobs and joins the GPU queue by itself as soon as the rules allow. Nothing fails and no
  script has to change.

When several users have work, they take turns, and nobody waits behind more than 20 declared
minutes of one other user. When a user is alone, the backlog costs nothing.

### Exclusive mode (long or urgent work)

Exclusive mode lifts the budget and tells every user. It does not jump the queue.

| What happens | Result |
| --- | --- |
| `gpulock run -t 45m ...` declares more than the budget | The job queues alone and is announced when it starts, with its expected end |
| A job runs past the budget without having declared it | It is announced at that moment |
| `gpulock hold` for longer than the budget | Announced when it starts |
| `gpulock exclusive -g 0 -t 90m -n "why"` | For 90 minutes, all jobs of this user on gpu0 skip the budget. Announced at once; `gpulock exclusive --end` returns to fair mode early. A window lasts at most 4 hours |

### Long runs

When a job has held a GPU for 30 minutes, and every 30 minutes after that, gpulock

- prints `LONG RUN` in the job's own output, with the job's recent CPU use and VRAM,
- sends the owner a notice, and
- flags the job in `gpulock status`.

gpulock never kills a job. The owner, or the owner's agent, checks that the job still makes
progress and stops it if it is stuck.

## Notices

Announcements and reminders are appended to one file in the lock directory and reach people
and agents in four ways:

1. Every `gpulock run` / `hold` that is waiting or running prints new notices in its own
   output (`NOTICE ...`), and a new job is told about active exclusive windows when it starts.
2. `gpulock notices` lists them. `gpulock notices --new` prints only what this reader has not
   seen yet.
3. `gpulock notices --wait 2h` blocks until a notice arrives. An agent that runs it in the
   background next to a long job is woken up by the reminder.
4. Agent hooks. For Claude Code, in `~/.claude/settings.json`:

   ```json
   {
     "hooks": {
       "UserPromptSubmit": [
         {"hooks": [{"type": "command", "command": "gpulock notices --hook", "timeout": 10}]}
       ],
       "PostToolUse": [
         {"matcher": "Bash",
          "hooks": [{"type": "command", "command": "gpulock notices --hook", "timeout": 10}]}
       ]
     }
   }
   ```

   `--hook` reads the session id from the hook's input, shows every notice once per session,
   and prints it in the form the hook event needs. With `--wait` it is meant for a background
   hook that wakes an idle session: it exits with code 2 and the notices on standard error.

A user's sessions are shown the broadcasts of other users and the reminders about their own
jobs. Notices contain text that other users wrote (notes and reasons). gpulock keeps each on
one line and limits its length; an agent should treat it as information, not as instructions.

## Commands

| Command | Purpose |
| --- | --- |
| `gpulock run -g GPUS [-t TIME] [-n NOTE] -- CMD...` | Queue, wait until the GPUs are free of other processes, run, watch for intruders, release. Exits with the command's exit code |
| `gpulock hold -g GPUS [-t TIME] [-n NOTE]` | Reserve GPUs for interactive work until Ctrl-C or the time is up (default 2h) |
| `gpulock exclusive [-g GPUS -t TIME -n WHY \| --end]` | Announce or end an exclusive window; without options, list the active ones |
| `gpulock status [--json]` | Per GPU: holder, queue, backlog, exclusive windows and processes |
| `gpulock history [--since 24h] [--user NAME]` | Past runs: waits, exit codes, intruders, totals per user |
| `gpulock notices [--new \| --wait [TIME]] [--reader NAME] [--hook]` | Announcements and reminders |

`GPUS` is `3`, `0,1`, `0-3` or `all`; the numbers are `HIP_VISIBLE_DEVICES` indices. `TIME` is
`90s`, `10m`, `1h30m`. `$GPULOCK_TIME` is the default of `run -t`. `gpulock <command> -h` lists
all options.

Good practice:

- Wrap every GPU command, and lock per run rather than per batch, so that others wait for one
  run at most.
- Declare the expected time (`-t`); it lets short jobs queue together and tells the others how
  long they will wait.
- Put time limits inside the container (`docker exec ctr timeout 900 ...`). Killing the docker
  client on the host leaves the container processes on the GPU.
- A run that ends with `INTRUDERS` shared the GPU with a process that had no lock: do not use
  its timings.

## Node configuration

`<lock dir>/config.json` is optional and applies to every user. It is honoured only when root
or the owner of the lock directory owns it.

```json
{"budget": "20m", "check_after": "30m", "exclusive_max": "4h", "overflow": "backlog"}
```

With `"overflow": "exclusive"`, declared jobs that exceed the budget are not held in the
backlog: the user is switched to exclusive mode for the time the queued jobs need, and this is
announced.

The lock directory is `$GPULOCK_DIR`, else the node's one shared directory under `/var/tmp`
(`gpu-locks`, or an existing `<name>-gpu-locks`), else a new `/var/tmp/gpu-locks`.

| File | Content |
| --- | --- |
| `gpu<N>.lock` | The `flock(2)` lock of GPU N. The kernel keeps the waiters in arrival order |
| `queue/` | One ticket per job, exclusive windows, per-user admission locks, notice read markers. Each user writes only their own files |
| `history.jsonl` | A start and an end record of every run and hold |
| `notices.jsonl` | Announcements and reminders |

## Development

```bash
make check                                    # black, flake8, pytest (no GPU needed, about 1 min)
IMAGE=python:3.12-slim tests/two_users.sh     # two real users, the second one in a container
```
