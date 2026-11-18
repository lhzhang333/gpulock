"""Unit tests of the pure parts: parsing, command-line recognition and the admission rule."""

import pytest


def ticket(pid, gpus=(0,), est=None, state="queued", submitted=None, locked=None):
    return {
        "pid": pid,
        "gpus": list(gpus),
        "est": est,
        "state": state,
        "submitted": float(pid if submitted is None else submitted),
        "locked": locked,
    }


@pytest.mark.parametrize(
    "text, seconds",
    [
        ("90", 90),
        ("90s", 90),
        ("30m", 1800),
        ("2h", 7200),
        ("1h30m", 5400),
        ("1.5h", 5400),
        ("1d", 86400),
    ],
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
        (1200, "20m"),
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
        "run.sh",
    ]
    assert gl.summarize(argv) == '"bench r1" docker exec c run.sh'
    assert gl.summarize(["gpulock", "hold", "-g", "0"]) == "gpulock hold"
    assert gl.summarize(["flock", "-w", "10", "/d/gpu0.lock", "python", "t.py"]) == "python t.py"


def test_one_line(gl):
    assert gl.one_line("a\nb\x1b[31m  c ") == "a b [31m  c"
    assert len(gl.one_line("x" * 1000)) == 400


def test_valid_ticket(gl):
    good = ticket(1, est=60)
    assert gl.valid_ticket(good)
    for change in (
        {"gpus": []},
        {"gpus": ["0"]},
        {"state": "?"},
        {"est": -1},
        {"est": "5m"},
        {"submitted": None},
    ):
        assert not gl.valid_ticket(dict(good, **change))


class TestJudge:
    """Per GPU: one job at a time, or declared jobs within the budget; a window lifts it."""

    NOW = 1000.0

    def judge(self, gl, job, others=(), window=(), **policy):
        return gl.judge(job, list(others), set(window), gl.Policy(**policy), self.NOW)

    def test_first_job_is_admitted(self, gl):
        verdict = self.judge(gl, ticket(1, state="backlog"))
        assert verdict.admit and verdict.mode == "fair"

    def test_undeclared_jobs_queue_one_at_a_time(self, gl):
        verdict = self.judge(
            gl, ticket(2, state="backlog"), [ticket(1, state="running", locked=990.0)]
        )
        assert not verdict.admit and verdict.why == "undeclared"
        # a declared job behind an undeclared one waits as well, and the other way round
        assert not self.judge(gl, ticket(2, est=60, state="backlog"), [ticket(1)]).admit
        assert not self.judge(gl, ticket(2, state="backlog"), [ticket(1, est=60)]).admit

    def test_declared_jobs_share_the_budget(self, gl):
        queued = [ticket(1, est=300), ticket(2, est=600)]
        assert self.judge(gl, ticket(3, est=300, state="backlog"), queued).admit  # 20m in total
        verdict = self.judge(gl, ticket(3, est=301, state="backlog"), queued)
        assert not verdict.admit and verdict.why == "budget"

    def test_a_running_job_counts_what_it_has_used(self, gl):
        overrun = ticket(1, est=60, state="running", locked=self.NOW - 900)  # declared 1m, ran 15m
        assert self.judge(gl, ticket(2, est=300, state="backlog"), [overrun]).admit
        assert not self.judge(gl, ticket(2, est=301, state="backlog"), [overrun]).admit

    def test_backlog_keeps_submission_order(self, gl):
        earlier = ticket(1, est=1200, state="backlog")
        verdict = self.judge(gl, ticket(2, est=10, state="backlog"), [earlier])
        assert not verdict.admit and verdict.why == "order"
        later = ticket(3, est=10, state="backlog")
        assert self.judge(gl, ticket(2, est=10, state="backlog"), [later]).admit

    def test_budget_is_per_gpu(self, gl):
        on_gpu1 = [ticket(1, gpus=[1])]
        assert self.judge(gl, ticket(2, gpus=[0], state="backlog"), on_gpu1).admit
        assert not self.judge(gl, ticket(2, gpus=[0, 1], state="backlog"), on_gpu1).admit

    def test_a_long_job_is_exclusive_but_still_queues_alone(self, gl):
        verdict = self.judge(gl, ticket(1, est=1201, state="backlog"))
        assert verdict.admit and verdict.mode == "exclusive" and not verdict.via_window
        assert self.judge(gl, ticket(1, est=1200, state="backlog")).mode == "fair"
        assert not self.judge(gl, ticket(2, est=1201, state="backlog"), [ticket(1, est=60)]).admit

    def test_a_window_lifts_the_budget(self, gl):
        queued = [ticket(1), ticket(2, est=3600)]
        verdict = self.judge(gl, ticket(3, state="backlog"), queued, window=[0])
        assert verdict.admit and verdict.mode == "exclusive" and verdict.via_window
        assert not self.judge(gl, ticket(3, gpus=[0, 1], state="backlog"), queued, window=[0]).admit
        # the user's own order still holds inside a window
        behind = self.judge(
            gl, ticket(3, state="backlog"), [ticket(2, state="backlog")], window=[0]
        )
        assert not behind.admit and behind.why == "order"

    def test_overflow_exclusive_admits_and_reports_the_total(self, gl):
        queued = [ticket(1, est=600), ticket(2, est=600)]
        verdict = self.judge(gl, ticket(3, est=600, state="backlog"), queued, overflow="exclusive")
        assert verdict.admit and verdict.mode == "exclusive" and verdict.via_window
        assert verdict.total == 1800
        # undeclared jobs still queue one at a time
        assert not self.judge(gl, ticket(3, state="backlog"), queued, overflow="exclusive").admit
