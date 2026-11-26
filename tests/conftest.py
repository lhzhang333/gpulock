"""Shared fixtures: every test gets its own lock directory and a node without GPUs."""

import fcntl
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "gpulock")


def load_module():
    loader = importlib.machinery.SourceFileLoader("gpulock", SCRIPT)
    spec = importlib.util.spec_from_loader("gpulock", loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules["gpulock"] = module
    sys.dont_write_bytecode, saved = True, sys.dont_write_bytecode  # no __pycache__ next to it
    try:
        loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = saved
    return module


@pytest.fixture(scope="session")
def gl():
    """The gpulock script, imported as a module."""
    return load_module()


class Node:
    """A private lock directory, and gpulock commands run against it."""

    def __init__(self, path):
        self.dir = str(path)
        self.env = dict(
            os.environ, GPULOCK_DIR=self.dir, GPULOCK_KFD=os.path.join(self.dir, "no-kfd")
        )
        self.env["GPULOCK_UPDATE"] = "off"  # the checkout under test is not to pull itself
        for name in ("GPULOCK_HELD", "GPULOCK_QUEUE", "HIP_VISIBLE_DEVICES"):
            self.env.pop(name, None)
        self.started = []

    def fake_gpus(self, count=4):
        """Let gpulock find `count` GPUs, in a KFD tree of our own (no real GPU is touched)."""
        kfd = os.path.join(self.dir, "kfd")
        for number in range(count + 1):  # node 0 is the CPU
            path = os.path.join(kfd, "topology", "nodes", str(number))
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "gpu_id"), "w") as f:
                f.write(str(1000 + number) if number else "0")
        os.makedirs(os.path.join(kfd, "proc"), exist_ok=True)
        self.env["GPULOCK_KFD"] = kfd

    def fake_process(self, gpu, pid=None, gb=1.0):
        """Pretend that a process (by default the test itself) uses VRAM on a GPU."""
        path = os.path.join(self.env["GPULOCK_KFD"], "proc", str(pid or os.getpid()))
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, f"vram_{1001 + gpu}"), "w") as f:
            f.write(str(int(gb * 2**30)))

    def configure(self, **policy):
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(policy, f)

    def run(self, *args, stdin=None, env=None, timeout=60):
        """Run `gpulock <args>` to the end."""
        return subprocess.run(
            [sys.executable, SCRIPT, *args],
            env=dict(self.env, **(env or {})),
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def start(self, *args, env=None):
        """Start `gpulock <args>` in the background."""
        proc = subprocess.Popen(
            [sys.executable, SCRIPT, *args],
            env=dict(self.env, **(env or {})),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.started.append(proc)
        return proc

    def status(self):
        return json.loads(self.run("status", "--json").stdout)

    def gpu(self, number=0):
        return next((g for g in self.status()["gpus"] if g["gpu"] == number), None)

    def lock(self, *gpus):
        """Take GPU locks the way a plain `flock` user does; close the descriptors to release."""
        fds = []
        for gpu in gpus:
            fd = os.open(os.path.join(self.dir, f"gpu{gpu}.lock"), os.O_RDONLY | os.O_CREAT, 0o666)
            fcntl.flock(fd, fcntl.LOCK_EX)
            fds.append(fd)
        return fds

    def wait_until(self, condition, timeout=20, what="condition"):
        deadline = time.time() + timeout
        while time.time() < deadline:
            value = condition()
            if value:
                return value
            time.sleep(0.1)
        raise AssertionError(f"timed out waiting for {what}")

    def history(self):
        path = os.path.join(self.dir, "history.jsonl")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f]

    def ended(self):
        """The end records, by note."""
        return {r["note"]: r for r in self.history() if r["event"] == "end"}

    def exclusive_log(self):
        path = os.path.join(self.dir, "exclusive.jsonl")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [json.loads(line) for line in f]

    def cleanup(self):
        for proc in self.started:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()


@pytest.fixture
def node(tmp_path):
    node = Node(tmp_path)
    yield node
    node.cleanup()
