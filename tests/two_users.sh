#!/usr/bin/env bash
# Two real users on one lock directory: the caller, and a second uid inside a container that
# shares the host's process IDs. Checks what one account cannot: that the users take turns,
# and that announcements reach the other user. Needs docker and an image with python3; no GPU.
#
#   IMAGE=python:3.12-slim tests/two_users.sh
set -euo pipefail

IMAGE=${IMAGE:?set IMAGE to a container image that has python3}
NAME=${NAME:-gpulock_two_users_$$}
OTHER_UID=${OTHER_UID:-23456} # must not be an account of this node
REPO=$(cd "$(dirname "$0")/.." && pwd)
DIR=$(mktemp -d /tmp/gpulock-two-users.XXXXXX)
chmod 1777 "$DIR"
export GPULOCK_DIR=$DIR GPULOCK_KFD=$DIR/no-kfd
ME=$(id -un)

cleanup() {
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    rm -rf "$DIR"
}
trap cleanup EXIT

# The container resolves the caller's uid to the same name as the host does.
echo "$ME:x:$(id -u):$(id -g)::/tmp:/bin/sh" >"$DIR/passwd"
docker run -d --rm --name "$NAME" --pid=host --network none -u "$OTHER_UID:$OTHER_UID" \
    -v "$DIR:$DIR" -v "$REPO:/repo:ro" -v "$DIR/passwd:/etc/passwd:ro" \
    -e GPULOCK_DIR -e GPULOCK_KFD "$IMAGE" sleep 600 >/dev/null

mine() { "$REPO/gpulock" "$@"; }
theirs() { docker exec "$NAME" python3 /repo/gpulock "$@"; }
fail() {
    echo "FAIL: $*" >&2
    exit 1
}
order() { # notes of the finished runs, in the order they locked the GPU
    python3 - "$DIR/history.jsonl" <<'PY'
import json, sys
runs = [json.loads(line) for line in open(sys.argv[1])]
print(" ".join(r["note"] for r in sorted(runs, key=lambda r: r["locked"]) if r["event"] == "end"))
PY
}

echo "== 1. the users take turns: three jobs of one user do not keep the other user waiting"
for n in 1 2 3; do
    mine run -g 0 -n "a$n" -- sleep 3 2>"$DIR/a$n.log" &
    sleep 0.3
done
theirs run -g 0 -n b1 -- sleep 1 2>"$DIR/b1.log"
wait
got=$(order)
[ "$got" = "a1 b1 a2 a3" ] || fail "run order: $got"
echo "   order: $got"

echo "== 2. an exclusive window is announced to the other user, not to its owner"
theirs run -g 0 -n b2 -- sleep 8 2>"$DIR/b2.log" &
sleep 1
mine exclusive -g 0 -t 10m -n "urgent: release validation" 2>/dev/null
wait
grep -q "NOTICE $ME entered exclusive mode on gpu0 for 10m" "$DIR/b2.log" ||
    fail "the running job of the other user did not show the announcement: $(cat "$DIR/b2.log")"
theirs notices --new | grep -q "$ME entered exclusive mode" || fail "notices --new of the other user"
[ -z "$(mine notices --new)" ] || fail "the owner was shown the own announcement"
theirs run -g 0 -n b3 -- true 2>"$DIR/b3.log"
grep -q "NOTICE $ME is in exclusive mode on gpu0" "$DIR/b3.log" ||
    fail "a new job of the other user was not told about the window: $(cat "$DIR/b3.log")"
mine exclusive --end 2>/dev/null

echo "== 3. each user sees the other user's jobs"
theirs run -g 0 -t 2m -n b4 -- sleep 4 2>/dev/null &
sleep 1.5
mine run -g 0 -t 1m -n a4 -- true 2>"$DIR/a4.log" &
sleep 1.5
mine status >"$DIR/status.mine"
theirs status >"$DIR/status.theirs"
wait
for f in "$DIR/status.mine" "$DIR/status.theirs"; do
    grep -q "HELD  $OTHER_UID pid .*\[fair, 2m declared, held" "$f" || fail "holder in $f: $(cat "$f")"
    grep -q "waits $ME pid .*\[fair, 1m declared\]" "$f" || fail "waiter in $f: $(cat "$f")"
done
grep -q "gpu0 is busy: $OTHER_UID pid .*ahead: 1 job(s), about 1m[0-9]*s declared" "$DIR/a4.log" ||
    fail "queue summary: $(cat "$DIR/a4.log")"

echo "== 4. a long-run reminder goes to the owner only"
echo '{"budget": "20m", "check_after": "2s"}' >"$DIR/config.json"
theirs run -g 0 -n b5 -- sleep 6 2>"$DIR/b5.log"
grep -q "LONG RUN: gpu0 held for" "$DIR/b5.log" || fail "no reminder: $(cat "$DIR/b5.log")"
theirs notices --new | grep -q 'your job "b5"' || fail "the owner did not get the reminder"
[ -z "$(mine notices --new)" ] || fail "the reminder reached another user"

echo "PASS"
