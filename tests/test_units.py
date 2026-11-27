"""Unit tests of the pure parts: parsing, command-line recognition and the queue rules."""

import pytest

NOW = 10000.0


def ticket(pid, user="me", gpus=(0,), state="queued", passed=True, slots=1, **extra):
    """A job of the queue as other gpulock processes see it; pid doubles as its arrival time."""
    data = {
        "user": user,
        "pid": pid,
        "gpus": list(gpus),
        "state": state,
        "passed": passed and state == "queued",
        "slots": slots,
        "submitted": float(pid),
        "admitted": None if state == "backlog" else float(pid),
    }
    data.update(extra)
    return data


def claim(user="boss", gpus=(0,), since=NOW - 600, last_active=NOW - 600, planned=None):
    return {
        "user": user,
        "gpus": list(gpus),
        "since": since,
        "last_active": last_active,
        "planned": planned,
        "note": "",
    }


@pytest.mark.parametrize(
    "text, seconds",
    [("90", 90), ("90s", 90), ("30m", 1800), ("2h", 7200), ("1h30m", 5400), ("1.5h", 5400)],
)
def test_to_seconds(gl, text, seconds):
    assert gl.to_seconds(text) == seconds


@pytest.mark.parametrize("text", ["", "abc", "10x", "m", "-5m", True])
def test_to_seconds_rejects(gl, text):
    with pytest.raises(ValueError):
        gl.to_seconds(text)


@pytest.mark.parametrize(
    "seconds, text",
    [
        (0, "0s"),
        (59, "59s"),
        (60, "1m"),
        (90, "1m30s"),
        (900, "15m"),
        (3600, "1h"),
        (5400, "1h30m"),
    ],
)
def test_fmt_duration(gl, seconds, text):
    assert gl.fmt_duration(seconds) == text


def test_parse_gpus(gl):
    assert gl.parse_gpus("3", 8) == [3]
    assert gl.parse_gpus("0,2", 8) == [0, 2]
    assert gl.parse_gpus("1-3", 8) == [1, 2, 3]
    assert gl.parse_gpus("all", 4) == [0, 1, 2, 3]
    assert gl.parse_gpus("5", 0) == [5]  # no GPU found on the node: trust the user
    for bad in ("8", "x", "", "2-1"):
        with pytest.raises(SystemExit):
            gl.parse_gpus(bad, 8)


@pytest.mark.parametrize(
    "argv, name",
    [
        (["docker", "exec", "-e", "A=1", "-w", "/x", "ctr", "python", "t.py"], "ctr"),
        (["docker", "exec", "-it", "--", "ctr", "bash"], "ctr"),
        (["docker", "container", "exec", "--env=A=1", "ctr", "ls"], "ctr"),
        (["docker", "run", "--rm", "--name", "ctr", "image"], "ctr"),
        (["docker", "run", "--name=ctr", "image"], "ctr"),
        (["docker", "run", "--rm", "image"], None),
        (["docker", "ps"], None),
        (["python", "docker", "exec", "ctr"], None),
    ],
)
def test_docker_target(gl, argv, name):
    assert gl.docker_target(argv) == name


def test_summarize(gl):
    argv = [
        "python3",
        "/x/gpulock",
        "run",
        "-g",
        "0",
        "-n",
        "bench r1",
        "--",
        "docker",
        "exec",
        "c",
    ]
    assert gl.summarize(argv) == '"bench r1" docker exec c'
    assert gl.summarize(["gpulock", "hold", "-g", "0"]) == "gpulock hold"
    assert gl.summarize(["flock", "-w", "10", "/d/gpu0.lock", "python", "t.py"]) == "python t.py"


def test_one_line(gl):
    assert gl.one_line("a\nb\x1b[31m  c ") == "a b [31m  c"
    assert len(gl.one_line("x" * 1000)) == 400


def test_valid_ticket(gl):
    good = ticket(1)
    assert gl.valid_ticket(good)
    for change in (
        {"gpus": []},
        {"gpus": ["0"]},
        {"state": "?"},
        {"submitted": None},
        {"admitted": "x"},
    ):
        assert not gl.valid_ticket(dict(good, **change))


def test_describe_claim(gl):
    text = gl.describe_claim(claim(since=NOW - 4500, planned=3600), NOW)
    assert "on gpu0 since" in text and "(1h15m), planned for 1h, 15m OVER" in text
    assert gl.describe_claim(claim(), NOW).endswith("no planned duration")


class TestFairMode:
    """A user's jobs join the queue in order, as many at a time as the job allows."""

    def judge(self, gl, job, tickets=(), claims=(), **policy):
        return gl.judge(job, list(tickets), list(claims), gl.Policy(**policy), NOW)

    def test_first_job_goes_straight_on(self, gl):
        verdict = self.judge(gl, ticket(1, state="backlog"))
        assert verdict.go and verdict.state == "queued" and verdict.mode == "fair"
        assert verdict.depth == 1

    def test_one_job_at_a_time_by_default(self, gl):
        for state in ("queued", "running"):
            verdict = self.judge(gl, ticket(2, state="backlog"), [ticket(1, state=state)])
            assert not verdict.go and verdict.state == "backlog" and verdict.why == "slots"

    def test_the_job_says_how_many_may_queue(self, gl):
        queued = [ticket(1, state="running"), ticket(2)]
        assert not self.judge(gl, ticket(3, state="backlog", slots=2), queued).go
        verdict = self.judge(gl, ticket(3, state="backlog", slots=3), queued)
        assert verdict.go and verdict.depth == 3

    def test_backlog_keeps_submission_order(self, gl):
        verdict = self.judge(gl, ticket(2, state="backlog"), [ticket(1, state="backlog")])
        assert not verdict.go and verdict.why == "order"
        assert self.judge(gl, ticket(2, state="backlog"), [ticket(3, state="backlog")]).go
        # a job that cannot go on (Ctrl-Z) does not keep the others waiting
        stopped = ticket(1, state="backlog", stopped=True)
        assert self.judge(gl, ticket(2, state="backlog"), [stopped]).go

    def test_slots_count_per_gpu_and_per_user(self, gl):
        assert self.judge(gl, ticket(2, gpus=[0], state="backlog"), [ticket(1, gpus=[1])]).go
        assert not self.judge(gl, ticket(2, gpus=[0, 1], state="backlog"), [ticket(1, gpus=[1])]).go
        assert self.judge(gl, ticket(2, state="backlog"), [ticket(1, user="other")]).go

    def test_a_queued_job_is_not_sent_back_to_the_backlog(self, gl):
        verdict = self.judge(gl, ticket(2, passed=False, depth=2), [ticket(1), ticket(3)])
        assert verdict.go and verdict.state == "queued" and verdict.depth == 2


class TestExclusiveMode:
    """Its user's jobs go first; the others stay in the queue and are let in one at a time."""

    def judge(self, gl, job, tickets=(), claims=(), **policy):
        return gl.judge(job, list(tickets), list(claims), gl.Policy(**policy), NOW)

    def test_its_user_skips_the_slots(self, gl):
        queued = [ticket(1, user="boss"), ticket(2, user="boss")]
        verdict = self.judge(gl, ticket(3, user="boss", state="backlog"), queued, [claim()])
        assert verdict.go and verdict.mode == "exclusive" and verdict.depth == 3
        # ... on the GPUs of the mode only
        other_gpu = self.judge(
            gl, ticket(3, user="boss", gpus=[0, 1], state="backlog"), queued, [claim()]
        )
        assert not other_gpu.go and other_gpu.mode == "fair"

    def test_others_join_the_queue_but_are_held(self, gl):
        busy = [ticket(1, user="boss", state="running")]
        verdict = self.judge(gl, ticket(2, state="backlog"), busy, [claim()])
        assert not verdict.go and verdict.state == "queued"
        assert verdict.why == "exclusive" and verdict.held_by == "boss"
        assert "boss is in exclusive mode on gpu0" in verdict.detail
        # a job on a GPU that the mode does not cover is not affected
        assert self.judge(gl, ticket(2, gpus=[1], state="backlog"), busy, [claim()]).go

    def test_others_are_held_while_its_user_may_come_back(self, gl):
        recent = claim(last_active=NOW - 299)
        assert not self.judge(gl, ticket(2, state="backlog"), [], [recent]).go
        idle = claim(last_active=NOW - 300)
        assert self.judge(gl, ticket(2, state="backlog"), [], [idle]).go
        assert self.judge(gl, ticket(2, state="backlog"), [], [recent], exclusive_grace=200).go

    def test_others_are_let_in_one_at_a_time(self, gl):
        idle = claim()
        for let_in in (ticket(1, user="other", state="running"), ticket(1, user="other")):
            verdict = self.judge(gl, ticket(2, passed=False), [let_in], [idle])
            assert not verdict.go and verdict.held_by == "boss"
        elsewhere = ticket(1, user="other", gpus=[1], state="running")
        assert self.judge(gl, ticket(2, passed=False), [elsewhere], [idle]).go

    def test_held_jobs_go_on_in_queue_order(self, gl):
        earlier = ticket(1, user="other", passed=False)
        verdict = self.judge(gl, ticket(2, passed=False), [earlier], [claim()])
        assert not verdict.go and verdict.why == "order"
        assert self.judge(
            gl, ticket(1, passed=False), [ticket(2, user="other", passed=False)], [claim()]
        ).go
        # also right after the mode has ended, and for a job that joins the queue just now
        assert not self.judge(gl, ticket(2, passed=False), [earlier]).go
        assert not self.judge(gl, ticket(3, state="backlog"), [earlier]).go
        # its user does not wait for the jobs that the mode holds
        boss = self.judge(gl, ticket(3, user="boss", state="backlog"), [earlier], [claim()])
        assert boss.go

    def test_a_job_that_waits_for_the_lock_is_sent_back(self, gl):
        waiting = ticket(2)  # passed: it blocks on the GPU lock
        assert self.judge(gl, waiting, [], []).go
        assert not self.judge(gl, waiting, [], [claim(last_active=NOW)]).go
        assert not self.judge(gl, waiting, [ticket(3, user="boss", state="backlog")], [claim()]).go


class TestClaimEnd:
    def end(self, gl, claim_, tickets=(), **policy):
        return gl.claim_end(claim_, list(tickets), gl.Policy(**policy), NOW)

    def test_on_while_its_user_has_jobs_or_had_one_lately(self, gl):
        assert self.end(gl, claim(last_active=NOW - 899)) is None
        assert self.end(gl, claim(last_active=NOW - 5000), [ticket(1, user="boss")]) is None

    def test_ends_without_a_job_of_its_user(self, gl):
        when, why = self.end(gl, claim(last_active=NOW - 900))
        assert when == NOW and why == "no job for 15m"
        # jobs of other users, or on other GPUs, do not keep it on
        others = [ticket(1, user="other"), ticket(2, user="boss", gpus=[1])]
        assert self.end(gl, claim(last_active=NOW - 900), others) is not None

    def test_ends_at_the_limit_even_with_jobs(self, gl):
        old = claim(since=NOW - 4 * 3600, last_active=NOW)
        when, why = self.end(gl, old, [ticket(1, user="boss", state="running")])
        assert when == NOW and why == "the 4h limit"


def auto(pid, user="me", pool=(0, 1, 2, 3), count=1, state="queued", **extra):
    """A job that gpulock places, not placed yet; pid doubles as its arrival time."""
    data = ticket(pid, user=user, gpus=(), state=state, passed=False, **extra)
    data.update(pool=list(pool), count=count)
    return data


def test_valid_ticket_of_jobs_that_gpulock_places(gl):
    assert gl.valid_ticket(auto(1)) and gl.valid_ticket(auto(1, count=4))
    assert gl.valid_ticket(dict(auto(1), gpus=[2]))  # placed
    assert not gl.valid_ticket(auto(1, count=5))
    assert not gl.valid_ticket(auto(1, state="running"))
    assert not gl.valid_ticket(dict(auto(1), pool=None))
    assert not gl.valid_ticket(dict(ticket(1), count=2))  # one GPU named, two counted
    legacy = ticket(1)  # gpulock 1.x writes neither count nor pool
    assert gl.valid_ticket(legacy) and gl.job_count(legacy) == 1


@pytest.mark.parametrize(
    "gpus, number, expected",
    [
        (None, None, ([], 1, [0, 1, 2, 3])),
        ("2", None, ([2], 1, None)),
        ("0-3", None, ([0, 1, 2, 3], 4, None)),
        (None, 2, ([], 2, [0, 1, 2, 3])),
        ("1-3", 1, ([], 1, [1, 2, 3])),
        ("0,1", 2, ([0, 1], 2, None)),  # nothing to pick
        (None, 4, ([0, 1, 2, 3], 4, None)),
    ],
)
def test_requested_gpus(gl, gpus, number, expected):
    from argparse import Namespace

    assert gl.requested_gpus(Namespace(gpus=gpus, num_gpus=number), 4) == expected


def test_requested_gpus_rejects(gl):
    from argparse import Namespace

    for gpus, number, count in ((None, 5, 4), ("0,1", 3, 4), (None, 0, 4), (None, None, 0)):
        with pytest.raises(SystemExit):
            gl.requested_gpus(Namespace(gpus=gpus, num_gpus=number), count)
    assert gl.requested_gpus(Namespace(gpus=None, num_gpus=None), 1) == ([0], 1, None)


@pytest.mark.parametrize(
    "argv, how",
    [
        (["docker", "exec", "-e", "HIP_VISIBLE_DEVICES", "ctr", "python"], "inherit"),
        (["docker", "exec", "--env=HIP_VISIBLE_DEVICES", "ctr", "python"], "inherit"),
        (["docker", "exec", "-eHIP_VISIBLE_DEVICES", "ctr", "python"], "inherit"),
        (["docker", "exec", "-it", "-e", "HIP_VISIBLE_DEVICES=1", "ctr", "x"], "set"),
        (["docker", "run", "--rm", "--env-file", "f", "image"], "file"),
        (["docker", "exec", "-e", "A=1", "-w", "/x", "ctr", "-e", "HIP_VISIBLE_DEVICES"], ""),
        (["docker", "container", "exec", "ctr", "ls"], ""),
        (["docker", "ps"], None),
        (["python", "t.py"], None),
    ],
)
def test_docker_env(gl, argv, how):
    assert gl.docker_env(argv, "HIP_VISIBLE_DEVICES") == how


class TestPlacement:
    """Without -g: one queue for all GPUs, and the first GPU that is idle."""

    def judge(self, gl, job, tickets=(), claims=(), idle=None, **policy):
        return gl.judge(job, list(tickets), list(claims), gl.Policy(**policy), NOW, idle)

    def test_takes_the_gpu_that_has_been_idle_longest(self, gl):
        verdict = self.judge(gl, auto(1), idle={0: 50.0, 1: 10.0, 2: 30.0})
        assert verdict.go and verdict.gpus == [1] and verdict.state == "queued"

    def test_waits_while_no_gpu_is_idle(self, gl):
        verdict = self.judge(gl, auto(1), idle={})
        assert not verdict.go and verdict.why == "busy" and verdict.state == "queued"
        assert "takes the first one that is" in verdict.detail
        # only the GPUs it may get count
        assert not self.judge(gl, auto(1, pool=[2, 3]), idle={0: 1.0}).go

    def test_jobs_that_named_a_gpu_go_first_there(self, gl):
        idle = {0: 1.0, 1: 2.0}
        for state, passed in (("queued", False), ("queued", True), ("running", False)):
            named = ticket(5, user="other", gpus=[0], state=state, passed=passed)
            assert self.judge(gl, auto(1), [named], idle=idle).gpus == [1]
        # ... but not jobs that wait in their backlog
        waiting = ticket(5, user="other", gpus=[0], state="backlog")
        assert self.judge(gl, auto(1), [waiting], idle=idle).gpus == [0]

    def test_earlier_jobs_pick_first(self, gl):
        idle = {0: 1.0, 1: 2.0}
        assert self.judge(gl, auto(2), [auto(1, user="other")], idle=idle).gpus == [1]
        verdict = self.judge(gl, auto(2), [auto(1, user="other")], idle={0: 1.0})
        assert not verdict.go and "(1 job(s) ahead of it)" in verdict.detail
        assert self.judge(gl, auto(1), [auto(2, user="other")], idle=idle).gpus == [0]
        # a job that cannot use the GPU does not take it
        assert self.judge(gl, auto(2), [auto(1, pool=[3])], idle={0: 1.0}).gpus == [0]

    def test_one_job_of_a_user_waits_for_a_free_gpu_at_a_time(self, gl):
        verdict = self.judge(gl, auto(2, state="backlog"), [auto(1)], idle={})
        assert not verdict.go and verdict.state == "backlog" and verdict.why == "slots"
        assert "in the queue for a free GPU" in verdict.detail
        assert self.judge(gl, auto(2, state="backlog", slots=2), [auto(1)], idle={}).state == (
            "queued"
        )
        # placed jobs of the user, and jobs of other users, do not count
        running = dict(auto(1, state="running"), gpus=[0])
        assert self.judge(gl, auto(2, state="backlog"), [running], idle={1: 1.0}).gpus == [1]
        assert self.judge(gl, auto(2, state="backlog"), [auto(1, user="b")], idle={}).state == (
            "queued"
        )

    def test_backlog_order_is_kept_per_kind_of_job(self, gl):
        named = ticket(1, gpus=[3], state="backlog")
        assert self.judge(gl, auto(2, state="backlog"), [named], idle={0: 1.0}).go
        verdict = self.judge(gl, auto(2, state="backlog"), [auto(1, state="backlog")])
        assert not verdict.go and verdict.why == "order"
        assert self.judge(gl, ticket(2, gpus=[3], state="backlog"), [auto(1, state="backlog")]).go

    def test_exclusive_mode_of_others_is_avoided(self, gl):
        busy = [ticket(1, user="boss", gpus=[0], state="running")]
        verdict = self.judge(gl, auto(2), busy, [claim()], idle={0: 1.0, 1: 2.0})
        assert verdict.go and verdict.gpus == [1]
        verdict = self.judge(gl, auto(2, pool=[0]), busy, [claim()], idle={0: 1.0})
        assert not verdict.go and verdict.why == "exclusive" and verdict.held_by == "boss"

    def test_in_exclusive_mode_the_jobs_go_to_its_gpus(self, gl):
        mine = claim(user="me", gpus=[2])
        verdict = self.judge(gl, auto(1), [], [mine], idle={0: 1.0, 2: 5.0})
        assert verdict.go and verdict.gpus == [2] and verdict.mode == "exclusive"
        # jobs of others that the mode holds back do not keep the GPU from its user
        held = ticket(5, user="other", gpus=[2], passed=False, held_by="me")
        assert self.judge(gl, auto(1), [held], [mine], idle={2: 5.0}).gpus == [2]
        assert not self.judge(gl, auto(1), [], [mine], idle={0: 1.0}).go


class TestMultiGpu:
    """A multi-GPU job goes first: no other job starts on its GPUs until it holds them."""

    def judge(self, gl, job, tickets=(), claims=(), idle=None, **policy):
        return gl.judge(job, list(tickets), list(claims), gl.Policy(**policy), NOW, idle)

    def test_single_gpu_jobs_wait_for_it_even_when_earlier(self, gl):
        multi = ticket(9, user="other", gpus=[0, 1], passed=False)
        verdict = self.judge(gl, ticket(5, gpus=[1], passed=False), [multi])
        assert not verdict.go and verdict.why == "multi" and verdict.behind["pid"] == 9
        assert "the multi-GPU job of other (pid 9, gpu0,1) goes first" in verdict.detail
        assert verdict.blocker == ("other", "multi-GPU job")
        # a job that waits for the GPU lock is sent back (the gate acts on this verdict)
        assert not self.judge(gl, ticket(5, gpus=[1]), [multi]).go
        # ... and one that joins the queue keeps its place
        assert self.judge(gl, ticket(10, gpus=[1], state="backlog"), [multi]).state == "queued"
        # other GPUs are not affected
        assert self.judge(gl, ticket(5, gpus=[2], passed=False), [multi]).go

    def test_until_it_holds_its_gpus(self, gl):
        for state in ("running", "backlog"):
            multi = ticket(9, user="other", gpus=[0, 1], state=state)
            assert self.judge(gl, ticket(5, gpus=[1], passed=False), [multi]).go
        stopped = ticket(9, user="other", gpus=[0, 1], passed=False, stopped=True)
        assert self.judge(gl, ticket(5, gpus=[1], passed=False), [stopped]).go

    def test_it_waits_for_the_jobs_at_the_lock_to_step_back(self, gl):
        job = ticket(9, gpus=[0, 1], passed=False)
        verdict = self.judge(gl, job, [ticket(5, user="other", gpus=[1])])
        assert not verdict.go and verdict.why == "drain"
        # not for jobs that are held back, nor for running ones (it waits at the lock)
        assert self.judge(gl, job, [ticket(5, user="other", gpus=[1], passed=False)]).go
        assert self.judge(gl, job, [ticket(5, user="other", gpus=[1], state="running")]).go

    def test_earlier_multi_gpu_jobs_go_first(self, gl):
        earlier = ticket(5, user="other", gpus=[0, 1], passed=False)
        verdict = self.judge(gl, ticket(9, gpus=[1, 2], passed=False), [earlier])
        assert not verdict.go and verdict.why == "multi" and verdict.behind["pid"] == 5
        later = ticket(12, user="other", gpus=[0, 1], passed=False)
        assert self.judge(gl, ticket(9, gpus=[1, 2], passed=False), [later]).go
        # the later one still keeps its other GPUs from single-GPU jobs
        reserved = gl.reservations([later, ticket(9, gpus=[1, 2], passed=False)])
        assert {g: t["pid"] for g, t in reserved.items()} == {0: 12, 1: 9, 2: 9}

    def test_own_single_gpu_jobs_do_not_keep_it_in_the_backlog(self, gl):
        mine = [ticket(1, gpus=[0], state="running"), ticket(2, gpus=[1], passed=False)]
        verdict = self.judge(gl, ticket(9, gpus=[0, 1], state="backlog"), mine)
        assert verdict.state == "queued" and verdict.depth == 1
        # ... nor in the backlog: it joins the queue before them
        in_backlog = mine + [ticket(3, gpus=[0], state="backlog")]
        verdict = self.judge(gl, ticket(9, gpus=[0, 1], state="backlog"), in_backlog)
        assert verdict.state == "queued" and verdict.go
        # but one multi-GPU job of a user at a time, and a single-GPU job waits behind it
        other_multi = [ticket(1, gpus=[1, 2])]
        assert self.judge(gl, ticket(9, gpus=[0, 1], state="backlog"), other_multi).why == "slots"
        assert self.judge(gl, ticket(9, gpus=[1], state="backlog"), other_multi).why == "slots"

    def test_exclusive_mode_beats_it(self, gl):
        multi = ticket(9, user="other", gpus=[0, 1], passed=False)
        mine = claim(user="me", gpus=[0])
        verdict = self.judge(gl, ticket(5, gpus=[0], passed=False), [multi], [mine])
        assert verdict.go and verdict.mode == "exclusive"
        # a multi-GPU job that an exclusive mode holds back keeps no GPU
        held = dict(multi, held_by="boss")
        assert self.judge(gl, ticket(5, gpus=[1], passed=False), [held]).go
        assert gl.reservations([held]) == {}

    def test_placed_multi_gpu_job_takes_the_first_free_gpus(self, gl):
        verdict = self.judge(gl, auto(9, count=2), idle={3: 1.0, 0: 2.0, 1: 3.0})
        assert verdict.go and verdict.gpus == [0, 3]
        verdict = self.judge(gl, auto(9, count=2), idle={0: 1.0})
        assert not verdict.go and verdict.why == "busy" and "waits until 2 of" in verdict.detail
        # single-GPU jobs at the lock step back first; held ones do not count
        at_lock = ticket(5, user="other", gpus=[1])
        assert not self.judge(gl, auto(9, count=2), [at_lock], idle={0: 1.0, 1: 2.0}).go
        held = ticket(5, user="other", gpus=[1], passed=False)
        assert self.judge(gl, auto(9, count=2), [held], idle={0: 1.0, 1: 2.0}).gpus == [0, 1]

    def test_waiting_placed_multi_gpu_job_keeps_all_its_gpus(self, gl):
        waiting = auto(9, user="other", count=2)
        verdict = self.judge(gl, auto(10), [waiting], idle={0: 1.0, 1: 2.0})
        assert not verdict.go and verdict.why == "multi" and verdict.behind["pid"] == 9
        assert self.judge(
            gl, auto(10, pool=[0, 1]), [auto(9, count=2, pool=[2, 3])], idle={0: 1.0}
        ).gpus == [0]
        assert not self.judge(gl, ticket(10, gpus=[3], passed=False), [waiting]).go


V21 = {"ver": "2.1.0"}  # a job whose gpulock has the wait limit of single-GPU jobs


class TestSingleWait:
    """A single-GPU job steps back for multi-GPU jobs for Policy.single_wait (10 min) at most."""

    def judge(self, gl, job, tickets=(), claims=(), idle=None, **policy):
        return gl.judge(job, list(tickets), list(claims), gl.Policy(**policy), NOW, idle)

    def test_then_the_later_multi_gpu_jobs_wait_for_it(self, gl):
        single = ticket(9000, gpus=[1], passed=False, **V21)  # 1000 s in the queue
        multi = ticket(9500, user="other", gpus=[0, 1], passed=False, **V21)
        assert self.judge(gl, single, [multi]).go
        verdict = self.judge(gl, multi, [single])
        assert not verdict.go and verdict.why == "single" and verdict.behind["pid"] == 9000
        assert verdict.blocker == ("me", "single-GPU job")
        assert "the single-GPU job of me (pid 9000, gpu1) has waited 10m" in verdict.detail
        assert gl.first_ahead(multi, [single, multi], gl.Policy(), NOW)["pid"] == 9000
        # ... also one that joins the queue now
        joining = ticket(9990, user="other", gpus=[0, 1], state="backlog", **V21)
        verdict = self.judge(gl, joining, [single])
        assert verdict.state == "queued" and verdict.why == "single"
        # other GPUs are not affected
        assert self.judge(gl, ticket(9500, user="other", gpus=[2, 3], passed=False), [single]).go

    def test_before_that_it_steps_back(self, gl):
        young = ticket(9450, gpus=[1], passed=False, **V21)  # 550 s in the queue
        multi = ticket(9500, user="other", gpus=[0, 1], passed=False, **V21)
        verdict = self.judge(gl, young, [multi])
        assert not verdict.go and verdict.why == "multi" and verdict.behind["pid"] == 9500
        assert "When this job has waited 10m in the queue" in verdict.detail
        assert self.judge(gl, multi, [young]).go
        assert gl.first_ahead(multi, [young, multi], gl.Policy(), NOW) is None
        # the limit is the node's (config.json); 0 is plain first come, first served
        assert self.judge(gl, young, [multi], single_wait=500).go
        assert self.judge(gl, multi, [young], single_wait=500).why == "single"
        fresh = ticket(9499, gpus=[1], passed=False, **V21)
        assert self.judge(gl, fresh, [multi], single_wait=0).go
        assert not self.judge(gl, fresh, [multi], single_wait=3600).go

    def test_multi_gpu_jobs_that_came_before_it_go_first(self, gl):
        single = ticket(9000, gpus=[1], passed=False, **V21)
        earlier = ticket(8000, user="other", gpus=[0, 1], passed=False, **V21)
        verdict = self.judge(gl, single, [earlier])
        assert not verdict.go and verdict.why == "multi"
        assert "When this job has waited" not in verdict.detail
        assert self.judge(gl, earlier, [single]).go
        # and so does one that already takes its GPUs; at its first lock it is sent back
        # (the gate acts on its verdict), and then the single-GPU job goes on
        at_lock = ticket(9500, user="other", gpus=[0, 1], **V21)
        assert not self.judge(gl, single, [at_lock]).go
        assert self.judge(gl, at_lock, [single]).why == "single"

    def test_the_multi_gpu_job_waits_until_it_has_run(self, gl):
        multi = ticket(9500, user="other", gpus=[0, 1], passed=False, **V21)
        running = ticket(9000, gpus=[1], state="running", locked=9700.0, **V21)
        verdict = self.judge(gl, multi, [running])
        assert not verdict.go and verdict.why == "single" and verdict.behind["pid"] == 9000
        # not for one that started before the multi-GPU job came, or that had not waited long:
        # it goes on to the locks and waits there, as for any running job
        before = ticket(9000, gpus=[1], state="running", locked=9400.0, **V21)
        assert self.judge(gl, multi, [before]).go
        short = ticket(9450, gpus=[1], state="running", locked=9700.0, **V21)
        assert self.judge(gl, multi, [short]).go

    def test_the_single_gpu_jobs_before_the_multi_gpu_job_go_with_it(self, gl):
        multi = ticket(9500, user="other", gpus=[0, 1, 2, 3], passed=False, **V21)
        due = ticket(9000, user="a", gpus=[0], passed=False, **V21)
        young = ticket(9450, user="b", gpus=[1], passed=False, **V21)
        later = ticket(9600, user="c", gpus=[1], passed=False, **V21)
        assert self.judge(gl, young, [multi, due, later]).go
        verdict = self.judge(gl, later, [multi, due, young])
        assert not verdict.go and verdict.why == "multi" and verdict.behind["pid"] == 9500
        # ... also while the one that had waited runs
        running = dict(due, state="running", locked=9700.0)
        assert self.judge(gl, young, [multi, running, later]).go
        # when it has ended, the multi-GPU job goes first again: the others step back
        assert not self.judge(gl, young, [multi, later]).go
        assert not self.judge(gl, dict(young, passed=True), [multi, later]).go
        assert self.judge(gl, multi, [dict(young, passed=True)]).why == "drain"

    def test_jobs_of_an_older_gpulock_keep_the_old_order(self, gl):
        single = ticket(9000, gpus=[1], passed=False, **V21)
        old_multi = ticket(9500, user="other", gpus=[0, 1], passed=False, ver="2.0.0")
        assert not self.judge(gl, single, [old_multi]).go
        multi = ticket(9500, user="other", gpus=[0, 1], passed=False, **V21)
        for ver in ("2.0.0", "1.1.0", None, "new"):
            assert self.judge(gl, multi, [dict(single, ver=ver)]).go
        assert gl.knows_single_wait({"ver": "2.1.0"}) and gl.knows_single_wait({"ver": "3.0.1"})
        assert gl.knows_single_wait({"ver": "2.10.0"}) and not gl.knows_single_wait({})

    def test_nobody_waits_for_a_job_that_cannot_go_on(self, gl):
        multi = ticket(9500, user="other", gpus=[0, 1], passed=False, **V21)
        single = ticket(9000, gpus=[1], passed=False, **V21)
        assert self.judge(gl, multi, [dict(single, held_by="boss")]).go
        assert self.judge(gl, multi, [dict(single, stopped=True)]).go
        assert self.judge(gl, multi, [dict(single, state="backlog", admitted=None)]).go

    def test_exclusive_mode_beats_it(self, gl):
        single = ticket(9000, user="other", gpus=[1], passed=False, **V21)
        mine = claim(user="me", gpus=[0, 1])
        verdict = self.judge(gl, ticket(9500, gpus=[0, 1], passed=False, **V21), [single], [mine])
        assert verdict.go and verdict.mode == "exclusive"
        # and nobody goes before a multi-GPU job in exclusive mode by the wait limit
        boss = ticket(9500, user="boss", gpus=[0, 1], passed=False, mode="exclusive", **V21)
        assert gl.first_ahead(boss, [dict(single, user="me"), boss], gl.Policy(), NOW) is None

    def test_a_job_that_gpulock_places(self, gl):
        multi = ticket(9500, user="other", gpus=[0, 1, 2, 3], passed=False, **V21)
        idle = {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0}
        due = auto(9000, **V21)
        verdict = self.judge(gl, due, [multi], idle=idle)
        assert verdict.go and verdict.gpus == [0]
        assert self.judge(gl, multi, [due]).why == "single"
        # a young one waits; with a job that has waited, it goes on too
        young = auto(9450, user="b", **V21)
        assert self.judge(gl, young, [multi], idle=idle).why == "multi"
        on_gpu0 = ticket(9000, user="a", gpus=[0], state="running", locked=9700.0, **V21)
        verdict = self.judge(gl, young, [multi, on_gpu0], idle={1: 2.0, 2: 3.0, 3: 4.0})
        assert verdict.go and verdict.gpus == [1]
        # jobs that named a GPU go first there when they joined the queue before the multi-GPU
        # job; those behind it do not wait for the GPU yet
        named = ticket(9400, user="c", gpus=[0], passed=False, **V21)
        assert self.judge(gl, due, [multi, named], idle=idle).gpus == [1]
        behind = ticket(9600, user="c", gpus=[0], passed=False, **V21)
        assert self.judge(gl, due, [multi, behind], idle=idle).gpus == [0]

    def test_a_multi_gpu_job_that_gpulock_places_takes_other_gpus(self, gl):
        pair = auto(9500, user="other", count=2, **V21)
        waiting = ticket(9000, gpus=[0], passed=False, **V21)
        idle = {0: 1.0, 1: 2.0, 2: 3.0}
        verdict = self.judge(gl, pair, [waiting], idle=idle)
        assert not verdict.go and verdict.why == "single"
        at_lock = dict(waiting, passed=True)
        assert self.judge(gl, pair, [at_lock], idle={1: 2.0, 2: 3.0}).gpus == [1, 2]
        running = ticket(9000, gpus=[0], state="running", locked=9700.0, **V21)
        assert self.judge(gl, pair, [running], idle={1: 2.0, 2: 3.0}).gpus == [1, 2]
