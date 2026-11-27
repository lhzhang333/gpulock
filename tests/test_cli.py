"""End-to-end tests: real gpulock processes on a private lock directory (no GPU needed).

They run as one user. What needs two users (taking turns, exclusive mode holding the jobs of
others back) is covered by the queue rules in test_units.py and by tests/two_users.sh.
"""

import fcntl
import json
import os
import signal
import sys
import time

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gpulock")


def what(job):
    """The note of a job in `status --json` ('"note" command ...' -> note)."""
    return job["what"].split('"')[1] if job and job["what"].startswith('"') else None


def holder(node):
    gpu = node.gpu()
    return what(gpu["holder"]) if gpu else None


def notes(jobs):
    return [what(job) for job in jobs]


def queue_files(node, suffix=".json"):
    path = os.path.join(node.dir, "queue")
    return sorted(x for x in os.listdir(path) if x.endswith(suffix)) if os.path.isdir(path) else []


# --------------------------------------------------------------------------- run


def test_run_passes_exit_code_and_records(node):
    result = node.run("run", "-g", "0", "-n", "first", "--", "sh", "-c", "exit 3")
    assert result.returncode == 3
    start, end = node.history()
    assert (start["event"], end["event"]) == ("start", "end")
    assert start["id"] == end["id"]
    assert end["exit"] == 3 and end["note"] == "first" and end["gpus"] == [0]
    assert end["mode"] == "fair" and end["depth"] == 1 and end["backlog_wait"] == 0
    assert queue_files(node) == []  # the ticket is gone


def test_run_sets_the_environment_of_the_command(node):
    command = "echo $GPULOCK_HELD/$HIP_VISIBLE_DEVICES"
    result = node.run("run", "-g", "1,2", "--", "sh", "-c", command)
    assert result.stdout.strip() == "1,2/1,2"


def test_run_reports_a_missing_command(node):
    result = node.run("run", "-g", "0", "--", "no-such-command-anywhere")
    assert result.returncode == 127
    assert node.ended()[""]["exit"] == 127


def test_nested_run_reuses_the_outer_lock(node):
    inner = f"{sys.executable} {SCRIPT}"
    result = node.run(
        "run", "-g", "0", "-n", "outer", "--", "sh", "-c", f"{inner} run -g 0 -- echo in"
    )
    assert result.returncode == 0 and "in" in result.stdout
    assert "(nested)" in result.stderr
    assert [r["note"] for r in node.history()] == [
        "outer",
        "outer",
    ]  # the inner run is not recorded
    other = node.run("run", "-g", "0", "--", "sh", "-c", f"{inner} run -g 1 -- echo in")
    assert other.returncode == 2 and "can deadlock" in other.stderr


def test_plain_flock_users_are_respected(node):
    path = os.path.join(node.dir, "gpu0.lock")
    fd = os.open(path, os.O_RDONLY | os.O_CREAT, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    job = node.start("run", "-g", "0", "-n", "behind-flock", "--", "true")
    node.wait_until(
        lambda: notes(node.gpu()["waiting"]) == ["behind-flock"], what="the job to queue"
    )
    assert node.gpu()["holder"]["tracked"] is False  # the test process: no ticket
    os.close(fd)
    assert job.wait(timeout=20) == 0
    record = node.ended()["behind-flock"]
    assert [b["gpu"] for b in record["blocked_by"]] == [0]


# --------------------------------------------------------------------------- fair mode


def test_jobs_queue_one_at_a_time_in_order(node):
    jobs = [node.start("run", "-g", "0", "-n", "j1", "--", "sleep", "2")]
    node.wait_until(lambda: holder(node) == "j1", what="j1 to hold the GPU")
    for name in ("j2", "j3"):
        jobs.append(node.start("run", "-g", "0", "-n", name, "--", "true"))
        node.wait_until(lambda: name in notes(node.gpu()["backlog"]), what=f"{name} in the backlog")
    gpu = node.gpu()
    assert notes(gpu["backlog"]) == ["j2", "j3"] and gpu["waiting"] == []
    assert [job.wait(timeout=30) for job in jobs] == [0, 0, 0]
    ended = node.ended()
    assert ended["j1"]["locked"] <= ended["j2"]["locked"] <= ended["j3"]["locked"]
    assert ended["j1"]["backlog_wait"] == 0 and ended["j2"]["backlog_wait"] >= 1
    assert "waits in your backlog" in jobs[1].stderr.read()


def test_queue_option_lets_several_jobs_queue(node):
    jobs = [node.start("run", "-g", "0", "-q", "2", "-n", "q1", "--", "sleep", "2")]
    node.wait_until(lambda: holder(node) == "q1", what="q1 to hold the GPU")
    jobs.append(node.start("run", "-g", "0", "-q", "2", "-n", "q2", "--", "true"))
    node.wait_until(lambda: notes(node.gpu()["waiting"]) == ["q2"], what="q2 in the GPU queue")
    jobs.append(node.start("run", "-g", "0", "-q", "2", "-n", "q3", "--", "true"))
    node.wait_until(lambda: notes(node.gpu()["backlog"]) == ["q3"], what="q3 in the backlog")
    assert notes(node.gpu()["waiting"]) == ["q2"]
    assert [job.wait(timeout=30) for job in jobs] == [0, 0, 0]
    ended = node.ended()
    assert ended["q2"]["backlog_wait"] == 0 and ended["q3"]["backlog_wait"] >= 1
    assert (ended["q1"]["depth"], ended["q2"]["depth"]) == (1, 2)
    assert "limit 2, set with -q" in jobs[2].stderr.read()


def test_queue_option_from_the_environment(node):
    env = {"GPULOCK_QUEUE": "2"}
    first = node.start("run", "-g", "0", "-n", "e1", "--", "sleep", "2", env=env)
    node.wait_until(lambda: holder(node) == "e1", what="e1 to hold the GPU")
    second = node.start("run", "-g", "0", "-n", "e2", "--", "true", env=env)
    node.wait_until(lambda: notes(node.gpu()["waiting"]) == ["e2"], what="e2 in the GPU queue")
    assert (first.wait(timeout=20), second.wait(timeout=20)) == (0, 0)
    assert node.run("run", "-g", "0", "-q", "0", "--", "true").returncode == 2
    bad = node.run("run", "-g", "0", "--", "true", env={"GPULOCK_QUEUE": "many"})
    assert bad.returncode == 2 and "GPULOCK_QUEUE" in bad.stderr


def test_many_queued_jobs_get_a_reminder(node):
    node.configure(queue_warn=1)
    first = node.start("run", "-g", "0", "-q", "5", "-n", "m1", "--", "sleep", "2")
    node.wait_until(lambda: holder(node) == "m1", what="m1 to hold the GPU")
    second = node.run("run", "-g", "0", "-q", "5", "-n", "m2", "--", "true")
    assert first.wait(timeout=20) == 0
    assert "REMINDER you now have 2 jobs in the queue of gpu0" in second.stderr
    assert "REMINDER" not in first.stderr.read()


def test_a_stale_ticket_does_not_block(node, gl):
    qdir = os.path.join(node.dir, "queue")
    os.makedirs(qdir)
    dead = {"user": gl.current_user(), "pid": 2**22 + 12345, "pid_start": 1.0, "gpus": [0]}
    dead.update(state="running", submitted=1.0, admitted=1.0)
    with open(os.path.join(qdir, f"{dead['user']}.{dead['pid']}.json"), "w") as f:
        json.dump(dead, f)
    assert node.run("run", "-g", "0", "-n", "alive", "--", "true").returncode == 0
    assert node.ended()["alive"]["backlog_wait"] == 0
    assert queue_files(node) == []  # removed as its owner


def test_terminating_a_backlog_job_leaves_the_queue_clean(node):
    first = node.start("run", "-g", "0", "-n", "first", "--", "sleep", "3")
    node.wait_until(lambda: holder(node) == "first", what="the first job to hold the GPU")
    victim = node.start("run", "-g", "0", "-n", "victim", "--", "true")
    node.wait_until(lambda: notes(node.gpu()["backlog"]) == ["victim"], what="the victim's backlog")
    victim.send_signal(signal.SIGTERM)
    assert victim.wait(timeout=10) == 128 + signal.SIGTERM
    assert len(queue_files(node)) == 1  # only the first job's ticket
    assert first.wait(timeout=20) == 0
    assert "victim" not in node.ended()  # it never held the GPU


def test_terminate_is_passed_to_the_running_command(node):
    job = node.start("run", "-g", "0", "-n", "term", "--", "sleep", "60")
    node.wait_until(lambda: holder(node) == "term", what="the job to hold the GPU")
    time.sleep(0.5)  # until the command has started
    job.send_signal(signal.SIGTERM)
    assert job.wait(timeout=20) == 128 + signal.SIGTERM
    assert node.ended()["term"]["exit"] == 128 + signal.SIGTERM
    assert node.gpu()["holder"] is None


def test_a_long_hold_reminds_the_owner(node):
    node.configure(hold_warn="2s")
    job = node.start("run", "-g", "0", "-n", "slow", "--watch", "1", "--", "sleep", "7")
    node.wait_until(lambda: node.gpu() and node.gpu()["holder"] and node.gpu()["holder"]["long"])
    assert "LONG HOLD" in node.run("status").stdout
    _, err = job.communicate(timeout=30)
    assert "REMINDER long hold: gpu0 held for" in err and "stop it if it is stuck" in err
    assert "CPU 0.00 cores" in err  # what the job did lately
    assert "REMINDER this run held gpu0 for" in err and "more than 2s" in err
    quick = node.run("run", "-g", "0", "--", "true")
    assert "REMINDER" not in quick.stderr


# --------------------------------------------------------------------------- exclusive mode


def test_exclusive_mode_on_and_off(node, gl):
    user = gl.current_user()
    assert "not on" in node.run("exclusive").stdout
    assert node.run("exclusive", "-t", "5m").returncode == 2  # no GPUs
    assert node.run("exclusive", "-g", "0", "-t", "5h").returncode == 2  # over the limit
    assert node.run("exclusive", "--end", "-g", "0").returncode == 2
    assert "not on for you" in node.run("exclusive", "--end").stderr

    on = node.run("exclusive", "-g", "0", "-t", "30m", "-n", "perf series")
    assert on.returncode == 0 and "you are in exclusive mode on gpu0" in on.stderr
    assert "REMINDER tell the other users now" in on.stderr
    shown = node.run("exclusive").stdout
    assert (
        f"{user} is in exclusive mode on gpu0" in shown and "planned for 30m: perf series" in shown
    )
    claim = node.gpu()["exclusive"]
    assert (claim["user"], claim["gpus"], claim["planned"]) == (user, [0], 1800)
    assert f"exclusive mode of {user} on gpu0" in node.run("status").stdout

    off = node.run("exclusive", "--end")
    assert off.returncode == 0 and "Tell the other users that you are done" in off.stderr
    assert node.gpu() is None  # nothing is left to show for gpu0
    start, end = node.exclusive_log()
    assert (start["event"], end["event"], end["why"]) == ("start", "end", "ended by the user")
    history = node.run("history").stdout
    assert (
        "exclusive mode:" in history and "ended by the user" in history and "perf series" in history
    )


def test_exclusive_mode_lifts_the_queue_limit_for_its_user(node):
    node.run("exclusive", "-g", "0", "-n", "urgent")
    jobs = [node.start("run", "-g", "0", "-n", "x1", "--", "sleep", "2")]
    node.wait_until(lambda: holder(node) == "x1", what="x1 to hold the GPU")
    jobs.append(node.start("run", "-g", "0", "-n", "x2", "--", "true"))
    node.wait_until(lambda: notes(node.gpu()["waiting"]) == ["x2"], what="x2 in the GPU queue")
    gpu = node.gpu()
    assert gpu["backlog"] == [] and gpu["waiting"][0]["mode"] == "exclusive"
    assert [job.wait(timeout=30) for job in jobs] == [0, 0]
    assert {r["mode"] for r in node.ended().values()} == {"exclusive"}
    first, last = (job.stderr.read() for job in jobs)
    assert "REMINDER you are in exclusive mode on gpu0" in first
    assert "End it as soon as you are done: gpulock exclusive --end" in first
    assert "REMINDER exclusive mode is still on and you have no further job" in last
    assert "no further job" not in first  # x2 was queued when x1 ended
    # a job on another GPU is an ordinary one
    node.run("run", "-g", "1", "-n", "elsewhere", "--", "true")
    assert node.ended()["elsewhere"]["mode"] == "fair"


def test_exclusive_mode_ends_without_jobs(node):
    node.configure(exclusive_idle="2s")
    node.run("exclusive", "-g", "0")
    assert (
        node.run("run", "-g", "0", "-n", "inside", "--", "sleep", "3").returncode == 0
    )  # keeps it on
    assert node.gpu()["exclusive"] is not None
    time.sleep(2.5)
    late = node.run("run", "-g", "0", "-n", "late", "--", "true")
    assert "your exclusive mode on gpu0 ended" in late.stderr and "no job for 2s" in late.stderr
    ended = node.ended()
    assert (ended["inside"]["mode"], ended["late"]["mode"]) == ("exclusive", "fair")
    assert node.exclusive_log()[-1]["why"] == "no job for 2s"
    assert "not on" in node.run("exclusive").stdout


def test_exclusive_mode_ends_at_the_limit(node):
    node.configure(exclusive_max="2s")
    node.run("exclusive", "-g", "0")
    job = node.run("run", "-g", "0", "-n", "long", "--", "sleep", "3")
    assert job.returncode == 0 and node.gpu()["exclusive"] is None
    assert node.exclusive_log()[-1]["why"] == "the 2s limit"


# --------------------------------------------------------------------------- hold, config


def test_hold_is_released_by_a_signal(node):
    hold = node.start("hold", "-g", "0", "-t", "10m", "-n", "debugging")
    node.wait_until(lambda: node.gpu() and node.gpu()["holder"], what="the hold")
    hold.send_signal(signal.SIGTERM)
    assert hold.wait(timeout=10) == 0
    (record,) = [r for r in node.history() if r["event"] == "end"]
    assert record["kind"] == "hold" and record["exit"] == 0 and record["mode"] == "fair"
    assert node.gpu()["holder"] is None


def test_a_bad_config_is_ignored(node):
    node.configure(hold_warn="soon")
    result = node.run("status", "--json")
    assert "ignoring" in result.stderr and json.loads(result.stdout)["policy"]["hold_warn"] == 900
    node.configure(hold_warm="5m")
    assert "unknown keys" in node.run("status").stderr
    node.configure(queue_warn=0)
    assert "queue_warn must be a positive integer" in node.run("status").stderr


# --------------------------------------------------------------------------- status, history


def test_status_and_history_text(node, gl):
    assert "gpu" not in node.run("status").stdout.splitlines()[-1]  # no GPU, no lock yet
    job = node.start("run", "-g", "0", "-n", "shown", "--", "sleep", "2")
    node.wait_until(lambda: holder(node) == "shown", what="the job to hold the GPU")
    text = node.run("status").stdout
    assert "gpu0  HELD" in text and "[fair, held" in text and '"shown" sleep 2' in text
    state = node.status()
    assert state["version"] == gl.__version__
    assert state["policy"] == {
        "queue_warn": 3,
        "hold_warn": 900,
        "single_wait": 600,
        "exclusive_grace": 300,
        "exclusive_idle": 900,
        "exclusive_max": 14400,
    }
    assert job.wait(timeout=20) == 0
    assert node.run("status").stdout.splitlines()[-1] == "gpu0  free"
    history = node.run("history", "--since", "1h").stdout
    assert "shown" in history and "1 runs/holds" in history and gl.current_user() in history
    assert "no gpulock runs" in node.run("history", "--user", "nobody-here").stdout
