#!/usr/bin/env bash
# Runs pg_backup.sh once a day at BACKUP_HOUR_UTC (2, unless set), for as long as it lives: the
# `backup` service of ops/deploy/compose.yml. A host with cron, or Kubernetes with a CronJob, runs
# pg_backup.sh itself and has no use for this.
#
# When BACKUP_DIR has no backup made since the last BACKUP_HOUR_UTC o'clock it makes one at once, so a new
# deployment has its first before the night, and a host that was off at the hour catches up. A run that fails is
# tried again every BACKUP_RETRY_S (900) until one succeeds: BackupStale alerts when none does.
set -euo pipefail
export LC_ALL=C  # [[ a < b ]] compares bytes

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${BACKUP_DIR:?set BACKUP_DIR to the folder the dumps go to}"
hour="${BACKUP_HOUR_UTC:-2}"
retry_s="${BACKUP_RETRY_S:-900}"
if ! [[ "$hour" =~ ^([0-9]|1[0-9]|2[0-3])$ ]]; then
    echo "BACKUP_HOUR_UTC must be an hour from 0 to 23 (got '$hour')" >&2
    exit 2
fi

# The shell is PID 1 of its container, where SIGTERM does nothing unless it is trapped; a trap runs
# only between commands, so each wait is a background one the signal can interrupt.
trap 'kill "${child:-}" 2>/dev/null || true; exit 0' TERM INT
wait_for() {
    "$@" &
    child=$!
    wait "$child"
}

# Seconds from now until the next BACKUP_HOUR_UTC o'clock: a whole day at the hour itself.
until_the_hour() {
    local now=$(($(date -u +%s) % 86400))
    echo $(((hour * 3600 - now + 86399) % 86400 + 1))
}

# That time, unix seconds, as pg_backup.sh writes it in a dump's name (GNU's date, else BSD's).
stamp_of() {
    date -u -d "@$1" +%Y%m%dT%H%M%SZ 2>/dev/null || date -u -r "$1" +%Y%m%dT%H%M%SZ
}

# By the time in the names, which sort as they were made. Not "one from the last 24 hours": a dump made late
# (a first deploy in the evening, a retry) would pass for tonight's, and the next come 47 hours after it.
has_one_since_the_hour() {
    local dump last_hour
    last_hour="$(stamp_of $(($(date -u +%s) + $(until_the_hour) - 86400)))"
    for dump in "$BACKUP_DIR"/inferroute-[0-9]*Z.dump; do
        [ -e "$dump" ] || continue  # no match: the pattern itself
        [[ "${dump##*/}" < "inferroute-$last_hour" ]] || return 0
    done
    return 1
}

back_up() {
    until wait_for "$here/pg_backup.sh"; do
        echo "the backup failed: trying again in $retry_s s" >&2
        wait_for sleep "$retry_s"
    done
}

has_one_since_the_hour || back_up
while :; do
    wait_for sleep "$(until_the_hour)"
    back_up
done
