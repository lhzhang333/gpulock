"""The self-update: gpulock installed as a git clone follows its upstream.

Everything is local: a bare repository plays the upstream, one clone of it is the installed
gpulock and another one publishes new versions. No network is used.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gpulock")

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


class Install:
    """An upstream repository, a clone that publishes to it, and the installed clone."""

    def __init__(self, root):
        self.root = str(root)
        self.upstream = os.path.join(self.root, "upstream.git")
        self.dev = os.path.join(self.root, "dev")
        self.clone = os.path.join(self.root, "install")
        self.lock_dir = os.path.join(self.root, "locks")
        os.makedirs(self.lock_dir)
        # No settings of the person who runs the tests, and no network.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("GPULOCK_", "GIT_"))}
        self.env.update(HOME=self.root, GPULOCK_DIR=self.lock_dir)
        self.env["GPULOCK_KFD"] = os.path.join(self.root, "no-kfd")
        self.git(self.root, "init", "-q", "--bare", self.upstream)
        self.git(self.upstream, "symbolic-ref", "HEAD", "refs/heads/main")
        self.git(self.root, "init", "-q", self.dev)
        self.git(self.dev, "checkout", "-q", "-b", "main")
        self.git(self.dev, "remote", "add", "origin", self.upstream)
        shutil.copy2(SCRIPT, os.path.join(self.dev, "gpulock"))
        self.write("SKILL.md", "rules\n")
        self.commit("first version")
        self.git(self.root, "clone", "-q", self.upstream, self.clone)

    def git(self, cwd, *args):
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        result = subprocess.run(
            ["git", "-C", cwd, *identity, *args], env=self.env, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def write(self, name, text):
        with open(os.path.join(self.dev, name), "w") as f:
            f.write(text)

    def commit(self, message):
        self.git(self.dev, "add", "-A")
        self.git(self.dev, "commit", "-q", "-m", message)
        self.git(self.dev, "push", "-q", "origin", "main")
        return self.git(self.dev, "rev-parse", "HEAD")

    def publish(self, version, message="new version"):
        """Push a commit to the upstream that changes the version of the script."""
        path = os.path.join(self.dev, "gpulock")
        with open(path) as f:
            lines = f.read().split("\n")
        lines = [
            f'__version__ = "{version}"' if x.startswith("__version__ = ") else x for x in lines
        ]
        with open(path, "w") as f:
            f.write("\n".join(lines))
        return self.commit(message)

    def head(self):
        return self.git(self.clone, "rev-parse", "HEAD")

    def gpulock(self, *args, **env):
        return subprocess.run(
            [sys.executable, os.path.join(self.clone, "gpulock"), *args],
            env=dict(self.env, **env),
            capture_output=True,
            text=True,
            timeout=60,
        )

    def versions(self):
        """The gpulock version that wrote each end record, by note."""
        with open(os.path.join(self.lock_dir, "history.jsonl")) as f:
            records = [json.loads(line) for line in f]
        return {r["note"]: r["ver"] for r in records if r["event"] == "end"}


@pytest.fixture
def install(tmp_path, gl):
    install = Install(tmp_path)
    install.old = gl.__version__
    return install


def test_nothing_happens_when_up_to_date(install):
    before = install.head()
    result = install.gpulock("run", "-g", "0", "-n", "same", "--", "true")
    assert result.returncode == 0 and "UPDATE" not in result.stderr
    assert install.head() == before and install.versions() == {"same": install.old}


def test_a_new_upstream_version_is_pulled_and_used(install):
    new = install.publish("9.9.9", "Add a feature")
    result = install.gpulock("run", "-g", "0", "-n", "updated", "--", "sh", "-c", "exit 3")
    assert result.returncode == 3  # the command still ran, on the new version
    assert f"UPDATED gpulock {install.old} -> 9.9.9" in result.stderr
    assert "1 commit(s); latest: Add a feature" in result.stderr
    assert "This run uses the new version" in result.stderr and "SKILL.md" not in result.stderr
    assert install.head() == new and install.versions() == {"updated": "9.9.9"}
    again = install.gpulock("run", "-g", "0", "--", "true")
    assert again.returncode == 0 and "UPDATE" not in again.stderr


def test_a_changed_skill_is_pointed_out(install):
    install.write("SKILL.md", "new rules\n")
    install.publish("9.9.9")
    result = install.gpulock("hold", "-g", "0", "-t", "1s")
    assert result.returncode == 0 and "UPDATED gpulock" in result.stderr
    assert "SKILL.md changed: read it again" in result.stderr


def test_notify_mode_only_tells(install):
    before = install.head()
    new = install.publish("9.9.9")
    result = install.gpulock("run", "-g", "0", "-n", "told", "--", "true", GPULOCK_UPDATE="notify")
    assert result.returncode == 0
    assert (
        f"UPDATE AVAILABLE for gpulock {install.old}: origin/main is at {new[:7]}" in result.stderr
    )
    assert install.head() == before and install.versions() == {"told": install.old}


def test_off_mode_and_read_only_commands_do_not_ask(install):
    before = install.head()
    install.publish("9.9.9")
    off = install.gpulock("run", "-g", "0", "--", "true", GPULOCK_UPDATE="off")
    status = install.gpulock("status")
    nested = install.gpulock("run", "-g", "0", "--", "true", GPULOCK_HELD="0")
    for result in (off, status, nested):
        assert result.returncode == 0 and "UPDATE" not in result.stderr
    assert install.head() == before
    assert install.gpulock("run", "-g", "0", "--", "true", GPULOCK_UPDATE="maybe").returncode == 2


def test_local_changes_are_not_overwritten(install):
    before = install.head()
    install.publish("9.9.9")
    with open(os.path.join(install.clone, "gpulock"), "a") as f:
        f.write("# a local change\n")
    result = install.gpulock("run", "-g", "0", "-n", "kept", "--", "true")
    assert result.returncode == 0
    assert "UPDATE AVAILABLE" in result.stderr and "has local changes" in result.stderr
    assert install.head() == before and install.versions() == {"kept": install.old}


def test_an_unreachable_upstream_does_not_stop_the_job(install):
    install.git(
        install.clone, "remote", "set-url", "origin", os.path.join(install.root, "gone.git")
    )
    result = install.gpulock("run", "-g", "0", "-n", "offline", "--", "true")
    assert result.returncode == 0 and "UPDATE" not in result.stderr
    assert install.versions() == {"offline": install.old}
    # ... and it is not asked again at once
    assert os.path.exists(os.path.join(install.clone, ".git", "gpulock-update-failed"))
    install.git(install.clone, "remote", "set-url", "origin", install.upstream)
    install.publish("9.9.9")
    assert "UPDATE" not in install.gpulock("run", "-g", "0", "--", "true").stderr
    os.remove(os.path.join(install.clone, ".git", "gpulock-update-failed"))
    assert "UPDATED gpulock" in install.gpulock("run", "-g", "0", "--", "true").stderr


def test_a_clone_ahead_of_its_upstream_is_left_alone(install):
    install.git(install.clone, "commit", "-q", "--allow-empty", "-m", "local work")
    before = install.head()
    result = install.gpulock("run", "-g", "0", "--", "true")
    assert result.returncode == 0 and "UPDATE" not in result.stderr and install.head() == before


def test_a_plain_copy_does_not_ask(install, tmp_path):
    copy = tmp_path / "copy"
    copy.mkdir()
    shutil.copy2(SCRIPT, copy / "gpulock")
    result = subprocess.run(
        [sys.executable, str(copy / "gpulock"), "run", "-g", "0", "--", "true"],
        env=install.env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and "UPDATE" not in result.stderr
