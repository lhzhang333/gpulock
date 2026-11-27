#!/usr/bin/env bash
# Two real users on one lock directory: the caller, and a second uid inside a container that
# shares the host's process IDs. Checks what one account cannot: that users take turns in fair
# mode, that exclusive mode puts its user's jobs first, that a multi-GPU job goes before the
# other user's jobs, that users take turns on the GPUs that gpulock picks, and that a single-GPU
# job waits for the other user's multi-GPU jobs for a limited time only. Needs docker and an
# image with python3; no GPU (the 4 GPUs are a fake KFD tree). Takes about two minutes.
#
#   IMAGE=python:3.12-slim tests/two_users.sh
set -euo pipefail

IMAGE=${IMAGE:?set IMAGE to a container image that has python3}
NAME=${NAME:-gpulock_two_users_$$}
OTHER_UID=${OTHER_UID:-23456} # must not be an account of this node
REPO=$(cd "$(dirname "$0")/.." && pwd)
DIR=$(mktemp -d /tmp/gpulock-two-users.XXXXXX)
chmod 1777 "$DIR"
export GPULOCK_DIR=$DIR GPULOCK_KFD=$DIR/kfd GPULOCK_UPDATE=off
ME=$(id -un)
for n in 0 1 2 3 4; do # node 0 is the CPU
    mkdir -p "$DIR/kfd/topology/nodes/$n"
    if [ "$n" = 0 ]; then echo 0; else echo $((1000 + n)); fi >"$DIR/kfd/topology/nodes/$n/gpu_id"
done
mkdir -p "$DIR/kfd/proc"
chmod -R a+rX "$DIR/kfd"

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
rm "$DIR/history.jsonl"

echo "== 4. a multi-GPU job goes before the other user's jobs on its GPUs"
theirs run -g 0 -q 2 -n t6 -- sleep 5 2>"$DIR/t6.log" & # runs
sleep 1
theirs run -g 0 -q 2 -n t7 -- sleep 1 2>"$DIR/t7.log" & # waits for the lock
sleep 0.5
mine run -g 0,1 -n m4 -- sleep 2 2>"$DIR/m4.log" &
sleep 1.5
theirs run -q 2 -n a1 -- sleep 1 2>"$DIR/a1.log" & # gpulock places it: not on gpu0 or gpu1
wait
expect_order "t6 a1 m4 t7"
[ "$(query 'runs["a1"]["gpus"] in ([2], [3])')" = True ] || fail "a1 on $(query 'runs["a1"]["gpus"]')"
[ "$(query "[b['user'] for b in runs['t7']['blocked_by'] if b['what'] == 'multi-GPU job']")" = "['$ME']" ] ||
    fail "the wait behind the multi-GPU job is not recorded: $(query 'runs["t7"]["blocked_by"]')"
grep -q "the multi-GPU job of $ME (pid .*gpu0,1) \"m4\" goes first" "$DIR/t7.log" ||
    fail "t7 was not told why it waits: $(cat "$DIR/t7.log")"
rm "$DIR/history.jsonl"

echo "== 5. placed by gpulock: one queue for both GPUs, and the users take turns"
for n in 1 2 3 4; do
    mine run -g 0,1 -N 1 -n "p$n" -- sleep 3 2>"$DIR/p$n.log" &
    sleep 0.3
done
sleep 1.5
theirs run -g 0,1 -N 1 -n q1 -- sleep 1 2>"$DIR/q1.log"
wait
echo "   order: $(query order)"
[ "$(query 'sorted(runs["p1"]["gpus"] + runs["p2"]["gpus"])')" = "[0, 1]" ] ||
    fail "p1 and p2 did not run side by side"
# p4 was submitted before q1, but q1 runs first: one job of each user waits for a GPU at a time
[ "$(query 'runs["p4"]["queued"] < runs["q1"]["queued"] and runs["q1"]["locked"] <= runs["p4"]["locked"]')" = True ] ||
    fail "the users did not take turns: $(query order)"
rm "$DIR/history.jsonl"

echo "== 6. a single-GPU job waits for the other user's multi-GPU jobs for a limited time"
echo '{"single_wait": "4s"}' >"$DIR/config.json"
mine run -g 0-3 -q 3 -n c1 -- sleep 8 2>"$DIR/c1.log" & # runs
sleep 1
theirs run -g 0 -n u1 -- sleep 2 2>"$DIR/u1.log" & # steps back for c2, for 4 s
sleep 1
mine run -g 0-3 -q 3 -n c2 -- sleep 1 2>"$DIR/c2.log" & # the next job of the chain
sleep 5.5
theirs status >"$DIR/status.theirs"
wait
expect_order "c1 u1 c2"
grep -q "\[fair, behind the single-GPU job of $OTHER_UID (pid .*)\]" "$DIR/status.theirs" ||
    fail "the multi-GPU job that gives way in status: $(cat "$DIR/status.theirs")"
grep -q "the single-GPU job of $OTHER_UID (pid .*gpu0) \"u1\" has waited 4s in the queue and goes first" "$DIR/c2.log" ||
    fail "c2 was not told why it waits: $(cat "$DIR/c2.log")"
grep -q "When this job has waited 4s in the queue" "$DIR/u1.log" ||
    fail "u1 was not told about the limit: $(cat "$DIR/u1.log")"
[ "$(query "[b['user'] for b in runs['c2']['blocked_by'] if b['what'] == 'single-GPU job']")" = "['$OTHER_UID']" ] ||
    fail "the wait for the single-GPU job is not recorded: $(query 'runs["c2"]["blocked_by"]')"

echo "PASS"
