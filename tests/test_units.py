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
