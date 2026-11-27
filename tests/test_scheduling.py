"""End-to-end tests of placement and multi-GPU jobs: real gpulock processes on fake GPUs.

The node has 4 GPUs in a KFD tree of the test's own (conftest.Node.fake_gpus): gpulock finds
them, and the test decides which of them look in use. No real GPU is touched.
"""

import os
import sys
import time

from test_cli import holder, notes, what

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gpulock")
SHOW_GPU = "echo $HIP_VISIBLE_DEVICES"


def placed_on(node, note):
    return node.ended()[note]["gpus"]


def holder_of(node, gpu):
    state = node.gpu(gpu)
    return what(state["holder"]) if state else None


# --------------------------------------------------------------------------- placement


def test_a_job_without_gpus_runs_on_a_free_one(node):
    node.fake_gpus(4)
    result = node.run(
        "run", "-n", "a", "--", "sh", "-c", SHOW_GPU, env={"HIP_VISIBLE_DEVICES": "7"}
    )
    assert result.returncode == 0, result.stderr
    (gpu,) = placed_on(node, "a")
    assert result.stdout.strip() == str(gpu)  # set by gpulock, whatever the environment said
    assert f"gpulock placed this job on gpu{gpu}" in result.stderr
    assert f"HIP_VISIBLE_DEVICES={gpu}; running" in result.stderr
    record = node.ended()["a"]
    assert record["auto"] is True and record["mode"] == "fair"
    assert "placed by gpulock" in node.run("history").stdout
    named = node.run("run", "-g", "2", "-n", "named", "--", "true")
    assert named.returncode == 0 and node.ended()["named"]["auto"] is False


def test_jobs_spread_over_the_free_gpus(node):
    node.fake_gpus(4)
    jobs = [node.start("run", "-n", f"s{i}", "--", "sleep", "4") for i in range(4)]
    assert [job.wait(timeout=60) for job in jobs] == [0, 0, 0, 0]
    ended = node.ended()
    assert sorted(g for r in ended.values() for g in r["gpus"]) == [0, 1, 2, 3]
    # they ran side by side: the last one started before the first one ended
    assert max(r["locked"] for r in ended.values()) < min(r["end"] for r in ended.values())


def test_a_job_takes_the_first_gpu_that_becomes_free(node):
    node.fake_gpus(4)
    fds = node.lock(0, 1, 3)  # held by plain flock users
    try:
        short = node.start("run", "-g", "2", "-n", "short", "--", "sleep", "2")
        node.wait_until(lambda: node.gpu(2)["holder"], what="the job on gpu2")
        job = node.start("run", "-n", "next", "--", "true")
        node.wait_until(
            lambda: notes(node.status()["any_gpu"]["waiting"]) == ["next"], what="the queue"
        )
        assert "any GPU (gpulock places these jobs" in node.run("status").stdout
        assert (short.wait(timeout=20), job.wait(timeout=20)) == (0, 0)
        assert placed_on(node, "next") == [2]
        assert "no GPU of gpu0,1,2,3 is free" in job.stderr.read()
    finally:
        for fd in fds:
            os.close(fd)


def test_a_gpu_in_use_without_the_lock_is_avoided(node):
    node.fake_gpus(4)
    for gpu in (0, 1, 3):
        node.fake_process(gpu)  # e.g. someone's notebook, or what a killed run left behind
    assert node.run("run", "-n", "x", "--", "true").returncode == 0
    assert placed_on(node, "x") == [2]


def test_jobs_that_name_a_gpu_go_first_there(node):
    node.fake_gpus(2)
    fds = node.lock(0)
    try:
        first = node.start("run", "-g", "1", "-n", "first", "--", "sleep", "2")
        node.wait_until(lambda: holder_of(node, 1) == "first", what="first on gpu1")
        named = node.start("run", "-g", "1", "-q", "2", "-n", "named", "--", "true")
        node.wait_until(lambda: notes(node.gpu(1)["waiting"]) == ["named"], what="named waits")
        placed = node.start("run", "-q", "2", "-n", "placed", "--", "true")
        assert (first.wait(timeout=20), named.wait(timeout=20)) == (0, 0)
        assert placed.wait(timeout=20) == 0
    finally:
        os.close(fds[0])
    ended = node.ended()
    assert ended["named"]["locked"] <= ended["placed"]["locked"]
    assert placed_on(node, "placed") == [1]


def test_several_gpus_picked_by_gpulock(node):
    node.fake_gpus(4)
    node.fake_process(1)
    result = node.run("run", "-N", "2", "-n", "pair", "--", "sh", "-c", SHOW_GPU)
    assert result.returncode == 0 and result.stdout.strip() == "0,2"
    assert placed_on(node, "pair") == [0, 2]
    some = node.run("run", "-g", "2-3", "-N", "1", "-n", "of", "--", "sh", "-c", SHOW_GPU)
    assert some.stdout.strip() in ("2", "3")
    assert node.run("run", "-N", "5", "--", "true").returncode == 2


def test_hold_without_gpus(node):
    node.fake_gpus(2)
    node.fake_process(0)
    hold = node.start("hold", "-t", "1s", "-n", "look")
    assert hold.wait(timeout=20) == 0
    assert "holding gpu1 (HIP_VISIBLE_DEVICES=1)" in hold.stderr.read()


def test_commands_that_would_use_another_gpu_are_refused(node):
    node.fake_gpus(4)
    docker = node.run("run", "--", "docker", "exec", "ctr", "python", "t.py")
    assert docker.returncode == 2 and "add `-e HIP_VISIBLE_DEVICES`" in docker.stderr
    fixed = node.run("run", "--", "sh", "-c", "HIP_VISIBLE_DEVICES=0 python t.py")
    assert fixed.returncode == 2 and "sets HIP_VISIBLE_DEVICES=0" in fixed.stderr
    rocr = node.run("run", "--", "true", env={"ROCR_VISIBLE_DEVICES": "1"})
    assert rocr.returncode == 2 and "$ROCR_VISIBLE_DEVICES is set" in rocr.stderr
    assert node.history() == []  # nothing was queued
    # with -g they are the user's business, as before
    assert (
        node.run("run", "-g", "0", "--", "sh", "-c", "HIP_VISIBLE_DEVICES=0 true").returncode == 0
    )


def test_no_gpus_found(node):
    result = node.run("run", "--", "true")  # no KFD tree: name the GPUs
    assert result.returncode == 2 and "no GPUs found" in result.stderr


def test_nested_run_without_gpus_uses_the_outer_ones(node):
    node.fake_gpus(4)
    inner = f"{sys.executable} {SCRIPT} run -n inner -- sh -c '{SHOW_GPU}'"
    result = node.run("run", "-g", "2", "-n", "outer", "--", "sh", "-c", inner)
    assert result.returncode == 0 and result.stdout.strip() == "2"
    assert "(nested)" in result.stderr
    wide = node.run("run", "-g", "0,1", "--", "sh", "-c", inner)
    assert wide.returncode == 2 and "name the GPUs of this run" in wide.stderr


# --------------------------------------------------------------------------- multi-GPU jobs


def test_a_multi_gpu_job_goes_first(node):
    node.fake_gpus(4)
    s1 = node.start("run", "-g", "0", "-q", "3", "-n", "s1", "--", "sleep", "3")
    node.wait_until(lambda: holder(node) == "s1", what="s1 to hold gpu0")
    s2 = node.start("run", "-g", "0", "-q", "3", "-n", "s2", "--", "sleep", "1")
    node.wait_until(lambda: notes(node.gpu(0)["waiting"]) == ["s2"], what="s2 at the lock")
    multi = node.start("run", "-g", "0,1", "-n", "multi", "--", "sleep", "2")
    node.wait_until(
        lambda: (node.gpu(1)["reserved"] or {}).get("what", "").startswith('"multi"'),
        what="gpu1 kept for the multi-GPU job",
    )
    text = node.wait_until(
        lambda: (lambda t: t if "behind the multi-GPU job of" in t else None)(
            node.run("status").stdout
        ),
        what="s2 to step back from the lock",
    )
    assert "kept free for the multi-GPU job of" in text and "waits" in text
    # a job that gpulock places does not start on its GPUs either
    other = node.start("run", "-n", "other", "--", "sleep", "1")
    assert [job.wait(timeout=30) for job in (s1, s2, multi, other)] == [0, 0, 0, 0]
    ended = node.ended()
    assert ended["s1"]["end"] <= ended["multi"]["locked"]
    assert ended["multi"]["end"] <= ended["s2"]["locked"]  # s2 waited for the lock before it
    assert placed_on(node, "other") in ([2], [3])
    waits = [b for b in ended["s2"]["blocked_by"] if b["what"] == "multi-GPU job"]
    assert waits and waits[0]["user"] == ended["multi"]["user"]
    assert "goes first: no other job starts on gpu0 before it" in s2.stderr.read()


def test_a_placed_multi_gpu_job_gets_the_first_gpus_that_are_free(node):
    node.fake_gpus(3)
    jobs = [
        node.start("run", "-g", str(g), "-n", f"r{g}", "--", "sleep", str(s))
        for g, s in ((0, 5), (1, 1), (2, 2))
    ]
    node.wait_until(lambda: all(node.gpu(g)["holder"] for g in range(3)), what="all GPUs held")
    pair = node.start("run", "-N", "2", "-n", "pair", "--", "sleep", "1")
    node.wait_until(lambda: notes(node.status()["any_gpu"]["waiting"]) == ["pair"], what="queue")
    # gpu1 ends first: it is kept free until gpu2 ends too; nothing else starts there
    late = node.start("run", "-g", "1", "-n", "late", "--", "true")
    assert [job.wait(timeout=30) for job in jobs + [pair, late]] == [0] * 5
    ended = node.ended()
    assert ended["pair"]["gpus"] == [1, 2]
    assert ended["pair"]["locked"] >= ended["r2"]["end"]
    assert ended["late"]["locked"] >= ended["pair"]["end"]
    assert ended["pair"]["end"] <= ended["r0"]["end"]  # did not wait for gpu0


# --------------------------------------------------------------------------- the wait limit


def status_with(node, text):
    """The text of `status` once it has `text` in it."""
    return node.wait_until(
        lambda: (lambda shown: shown if text in shown else None)(node.run("status").stdout),
        what=f"status to show {text!r}",
    )


def test_a_single_gpu_job_waits_for_multi_gpu_jobs_for_a_limited_time(node):
    node.fake_gpus(2)
    node.configure(single_wait="4s")
    m1 = node.start("run", "-g", "0,1", "-q", "6", "-n", "m1", "--", "sleep", "8")
    node.wait_until(lambda: holder(node) == "m1", what="m1 to hold the GPUs")
    single = node.start("run", "-g", "0", "-q", "6", "-n", "single", "--", "sleep", "2")
    node.wait_until(lambda: notes(node.gpu(0)["waiting"]) == ["single"], what="single in the queue")
    m2 = node.start("run", "-g", "0,1", "-q", "6", "-n", "m2", "--", "sleep", "1")
    # first the multi-GPU job goes before it, as ever ...
    status_with(node, "behind the multi-GPU job of")
    # ... and when it has waited 4 s, the multi-GPU job steps back from the lock for it
    text = status_with(node, "behind the single-GPU job of")
    assert "after the single-GPU jobs that joined the queue before it" in text
    assert "has waited 4s" in text
    state = node.gpu(1)
    assert what(state["reserved"]) == "m2" and what(state["reserved_after"]) == "single"
    assert [job.wait(timeout=40) for job in (m1, single, m2)] == [0, 0, 0]
    ended = node.ended()
    assert ended["m1"]["end"] <= ended["single"]["locked"]
    assert ended["single"]["end"] <= ended["m2"]["locked"]  # it ran before the multi-GPU job
    waits = [b for b in ended["m2"]["blocked_by"] if b["what"] == "single-GPU job"]
    assert waits and waits[0]["user"] == ended["single"]["user"] and waits[0]["waited"] >= 2
    assert "has waited 4s in the queue and goes first" in m2.stderr.read()
    told = single.stderr.read()
    assert "When this job has waited 4s in the queue, the multi-GPU jobs that joined" in told


def test_single_gpu_jobs_go_together_when_one_has_waited(node):
    node.fake_gpus(4)
    node.configure(single_wait="5s")
    m1 = node.start("run", "-g", "0-3", "-q", "6", "-n", "m1", "--", "sleep", "9")
    node.wait_until(lambda: holder(node) == "m1", what="m1 to hold the GPUs")
    first = node.start("run", "-g", "0", "-q", "6", "-n", "first", "--", "sleep", "3")
    node.wait_until(lambda: notes(node.gpu(0)["waiting"]) == ["first"], what="first in the queue")
    time.sleep(3.5)
    other = node.start("run", "-q", "6", "-n", "other", "--", "sleep", "1")  # any GPU
    node.wait_until(
        lambda: notes(node.status()["any_gpu"]["waiting"]) == ["other"], what="other in the queue"
    )
    m2 = node.start("run", "-g", "0-3", "-q", "6", "-n", "m2", "--", "sleep", "1")
    status_with(node, "behind the single-GPU job of")
    late = node.start("run", "-g", "1", "-q", "6", "-n", "late", "--", "true")
    assert [job.wait(timeout=40) for job in (m1, first, other, m2, late)] == [0] * 5
    ended = node.ended()
    # `first` had waited 5 s: m2 waited for it, and `other`, which joined the queue before m2,
    # ran beside it on a GPU that would have been kept free otherwise
    assert ended["first"]["end"] <= ended["m2"]["locked"]
    assert ended["other"]["gpus"] != [0]
    assert ended["other"]["locked"] < ended["first"]["end"]
    assert ended["other"]["end"] <= ended["m2"]["locked"]
    # a single-GPU job that came after m2 waits for it
    assert ended["late"]["locked"] >= ended["m2"]["end"]
