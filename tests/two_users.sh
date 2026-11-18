#!/usr/bin/env bash
# Two real users on one lock directory: the caller, and a second uid inside a container that
# shares the host's process IDs. Checks what one account cannot: that users take turns in fair
# mode, and that exclusive mode puts its user's jobs first. Needs docker and an image with
# python3; no GPU. Takes about one minute.
#
#   IMAGE=python:3.12-slim tests/two_users.sh
set -euo pipefail

IMAGE=${IMAGE:?set IMAGE to a container image that has python3}
NAME=${NAME:-gpulock_two_users_$$}
OTHER_UID=${OTHER_UID:-23456} # must not be an account of this node
REPO=$(cd "$(dirname "$0")/.." && pwd)
DIR=$(mktemp -d /tmp/gpulock-two-users.XXXXXX)
chmod 1777 "$DIR"
export GPULOCK_DIR=$DIR GPULOCK_KFD=$DIR/no-kfd GPULOCK_UPDATE=off
ME=$(id -un)

cleanup() {
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    rm -rf "$DIR"
}
trap cleanup EXIT

# The container resolves the caller's uid to the same name as the host does.
echo "$ME:x:$(id -u):$(id -g)::/tmp:/bin/sh" >"$DIR/passwd"
echo '{"exclusive_grace": "4s", "exclusive_idle": "14s"}' >"$DIR/config.json"
docker run -d --rm --name "$NAME" --pid=host --network none -u "$OTHER_UID:$OTHER_UID" \
    -v "$DIR:$DIR" -v "$REPO:/repo:ro" -v "$DIR/passwd:/etc/passwd:ro" \
    -e GPULOCK_DIR -e GPULOCK_KFD -e GPULOCK_UPDATE "$IMAGE" sleep 600 >/dev/null

mine() { "$REPO/gpulock" "$@"; }
theirs() { docker exec "$NAME" python3 /repo/gpulock "$@"; }
fail() {
    echo "FAIL: $*" >&2
    exit 1
}
query() { # query <python expression over `runs`, the end records by note>
    python3 - "$DIR/history.jsonl" "$1" <<'PY'
import json, sys
ended = [json.loads(line) for line in open(sys.argv[1])]
ended = sorted((r for r in ended if r["event"] == "end"), key=lambda r: r["locked"])
runs = {r["note"]: r for r in ended}
order = " ".join(r["note"] for r in ended)
print(eval(sys.argv[2]))
PY
}
expect_order() {
    local got
    got=$(query order)
    [ "$got" = "$1" ] || fail "run order: $got (expected: $1)"
    echo "   order: $got"
}

echo "== 1. fair mode: the users take turns"
for n in 1 2 3; do
    mine run -g 0 -n "a$n" -- sleep 3 2>"$DIR/a$n.log" &
    sleep 0.3
done
theirs run -g 0 -n b1 -- sleep 1 2>"$DIR/b1.log"
wait
expect_order "a1 b1 a2 a3"
rm "$DIR/history.jsonl"

echo "== 2. exclusive mode: its user's jobs go first, queued jobs of the other user are held"
theirs run -g 0 -q 3 -n t1 -- sleep 4 2>"$DIR/t1.log" & # runs
sleep 1
theirs run -g 0 -q 3 -n t2 -- sleep 3 2>"$DIR/t2.log" & # waits for the lock
sleep 0.5
theirs run -g 0 -q 3 -n t3 -- sleep 1 2>"$DIR/t3.log" &
sleep 0.5
mine exclusive -g 0 -t 10m -n "perf series" 2>"$DIR/on.log"
mine run -g 0 -n m1 -- sleep 2 2>"$DIR/m1.log" &
sleep 2.5
theirs status >"$DIR/status.theirs"
if theirs exclusive -g 0 2>"$DIR/second.log"; then fail "a second user turned exclusive mode on"; fi
grep -q "$ME is in exclusive mode on gpu0 .*: one user at a time" "$DIR/second.log" ||
    fail "refusal: $(cat "$DIR/second.log")"
sleep 1.5
mine run -g 0 -n m2 -- sleep 2 2>"$DIR/m2.log" & # while m1 runs
wait
expect_order "t1 m1 m2 t2 t3"
grep -q "waits $OTHER_UID pid .*\[fair, behind the exclusive mode of $ME\]" "$DIR/status.theirs" ||
    fail "held job in status: $(cat "$DIR/status.theirs")"
grep -q "exclusive mode of $ME on gpu0 since .*planned for 10m: perf series" "$DIR/status.theirs" ||
    fail "exclusive mode in status: $(cat "$DIR/status.theirs")"
grep -q "$ME is in exclusive mode on gpu0 .*perf series. This job keeps its place" "$DIR/t2.log" ||
    fail "the held job was not told why it waits: $(cat "$DIR/t2.log")"
grep -q "REMINDER you are in exclusive mode on gpu0 .* job(s) of other users wait" "$DIR/m1.log" ||
    fail "no reminder for the user of exclusive mode: $(cat "$DIR/m1.log")"
grep -q "REMINDER exclusive mode is still on and you have no further job" "$DIR/m2.log" ||
    fail "no reminder after the last job: $(cat "$DIR/m2.log")"
[ "$(query 'runs["m1"]["mode"], runs["t2"]["mode"]')" = "('exclusive', 'fair')" ] || fail "modes"
[ "$(query "[b['user'] for b in runs['t2']['blocked_by'] if b['what'] == 'exclusive mode']")" = "['$ME']" ] ||
    fail "the wait behind exclusive mode is not recorded: $(query 'runs["t2"]["blocked_by"]')"
# m2 ended about 4s before t2 was let in: the grace period
gap=$(query 'runs["t2"]["locked"] - runs["m2"]["end"]')
[ "$gap" -ge 4 ] && [ "$gap" -le 7 ] || fail "t2 was let in ${gap}s after the last exclusive job"
rm "$DIR/history.jsonl"

echo "== 3. ending exclusive mode lets the held jobs go on, in order"
mine exclusive -g 0 -n "again" 2>/dev/null
mine run -g 0 -n m3 -- sleep 4 2>"$DIR/m3.log" &
sleep 1
theirs run -g 0 -q 2 -n t4 -- sleep 1 2>"$DIR/t4.log" &
sleep 0.3
theirs run -g 0 -q 2 -n t5 -- sleep 1 2>"$DIR/t5.log" &
sleep 1
mine exclusive --end 2>"$DIR/off.log"
grep -q "exclusive mode on gpu0 ended" "$DIR/off.log" || fail "end: $(cat "$DIR/off.log")"
wait
expect_order "m3 t4 t5"
theirs history --since 10m | grep -q "$ME .*gpu0 .*ended by the user.*: again" ||
    fail "exclusive mode missing in history: $(theirs history --since 10m)"

echo "PASS"
