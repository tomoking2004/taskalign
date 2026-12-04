#!/usr/bin/env bash
# Keep a Remote Control server up on the lab machine, so the phone can always reach the
# session that watches a long job.
#
#   bash scripts/remote_control.sh             run in the foreground (the loop below)
#   systemctl --user start taskalign-rc        the same, in tmux session "rc", under systemd
#
# The server exits on its own — after about ten minutes without the network, or when the
# process is stopped — and the documentation promises no restart. This loop is the
# restart. Each time the server exits, it brings back the session the last server here
# started with (`--continue`, which works for about four hours after the server stopped),
# so the conversation that watches the job carries on. Only when that is refused does it
# start a fresh session; the old one can still be opened with `claude --resume`.
#
# The job must not depend on this. Stopping the service kills every process in its
# cgroup (KillMode=control-group). A job started from a session it serves lands in that
# cgroup, and so does one started in tmux, whose default server this service owns; so
# start the job in a scope of its own (`systemd-run --user --scope`, README).

set -uo pipefail
cd "$(dirname "$0")/.."

NAME=taskalign
LOG=logs/remote-control.log
mkdir -p logs

say() { printf '%s  %s\n' "$(date '+%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"; }

while true; do
    started=$(date +%s)
    say "reattach"
    claude remote-control --continue --name "$NAME"
    code=$?
    # A refusal to reattach comes back at once; a server that ran for a while and then
    # lost the network does not, and is reattached on the next pass.
    if (( $(date +%s) - started < 30 )); then
        say "reattach refused ($code); new session"
        claude remote-control --name "$NAME"
        code=$?
    fi
    say "exited ($code); restart in 30 s"
    sleep 30
done
