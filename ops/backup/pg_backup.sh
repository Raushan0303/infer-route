#!/usr/bin/env bash
# The nightly logical backup of InferRoute's Postgres (OP-11): one pg_dump, kept 30 days.
#
#   BACKUP_DSN=postgresql://backup@db:5432/inferroute BACKUP_DIR=/backups ops/backup/pg_backup.sh
#
# Run it once a night, as a role that can read every table: ops/deploy/compose.yml runs it from
# ops/backup/nightly.sh, and any cron or scheduled job can run it instead. Put the
# password in PGPASSWORD or a ~/.pgpass file (PGPASSFILE), never in the DSN: a DSN on a command
# line shows in `ps`. Copy BACKUP_DIR off the database host (object storage with its own
# retention); a dump on the same disk as the database dies with it.
#
# - The dump is pg_dump's custom format (compressed; pg_restore can restore one table from it).
# - It is written under a temporary name and renamed only once pg_restore has read all of it,
#   every table's data included (into /dev/null), so a dump cut short (a full disk, a lost
#   connection) never looks like a backup. `pg_restore --list` would not do: it reads only the
#   table of contents at the front, and passes a dump cut off halfway through its data.
# - A dump without usage_log fails too. A new deployment's first run used to come before the gateway had
#   made its tables, and an empty dump counted as that day's backup.
# - Once the dump is in place, its time and size are written to BACKUP_METRICS_FILE (when set), in
#   Prometheus's text format, for node_exporter's textfile collector: the alert BackupStale reads
#   them. A run that fails leaves the last success standing, so its age grows until the alert fires.
#   BackupShrunk reads the size: a dump of a database that lost its rows is whole too.
# - Dumps older than BACKUP_KEEP_DAYS (30) are removed after a new one is in place, and before it is
#   written what a killed run left (its temporary file, untouched for a day); nothing else in
#   BACKUP_DIR is touched.
# - Once the dump is in place the backup has succeeded, and the script exits 0 whatever follows. An old
#   dump or a metric that cannot be written is a warning: a failure would have the caller dump the
#   whole database again, and again. BackupStale still tells of a metric that stopped moving.
# - PG_BIN names the folder of pg_dump and pg_restore when they are not on PATH. pg_dump must be at
#   least the server's major version.
#
# Point-in-time recovery (WAL archiving) is the host's: a managed Postgres offers it, and with it
# this nightly dump is the second copy. OPERATIONS.md, "Backups and restore", has both, and the
# restore drill (ops/backup/restore_drill.py) that proves a dump restores.
set -euo pipefail

: "${BACKUP_DSN:?set BACKUP_DSN to the database to back up (no password in it)}"
: "${BACKUP_DIR:?set BACKUP_DIR to the folder the dumps go to}"
keep_days="${BACKUP_KEEP_DAYS:-30}"
if ! [[ "$keep_days" =~ ^[0-9]+$ ]] || [ "$keep_days" -lt 1 ]; then
    echo "BACKUP_KEEP_DAYS must be a whole number of days, at least 1 (got '$keep_days')" >&2
    exit 2
fi
PG_DUMP="${PG_BIN:+$PG_BIN/}pg_dump"
PG_RESTORE="${PG_BIN:+$PG_BIN/}pg_restore"

mkdir -p "$BACKUP_DIR"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
final="$BACKUP_DIR/inferroute-$stamp.dump"
partial="$BACKUP_DIR/.inferroute-$stamp.dump.partial"
trap 'rm -f "$partial"' EXIT

# A run that is killed (SIGKILL, a lost host) cannot remove its temporary file, which may be as large as a
# whole dump. A run still going has written to its own within the day.
find "$BACKUP_DIR" -maxdepth 1 -type f -name '.inferroute-*.dump.partial' -mtime +0 -print -delete \
    | sed 's/^/removed, left by a run that was killed: /' \
    || echo "warning: could not remove what killed runs left in $BACKUP_DIR" >&2

"$PG_DUMP" --format=custom --no-owner --file "$partial" "$BACKUP_DSN"
"$PG_RESTORE" --file=/dev/null "$partial"  # readable to its end, or this backup failed
# No -q: a grep that stops early breaks pg_restore's pipe, which pipefail calls a failure.
if ! "$PG_RESTORE" --list "$partial" | grep -E ' TABLE DATA [^ ]+ usage_log ' >/dev/null; then
    echo "the dump holds no usage_log, the bill of record: not a backup of InferRoute's database (is" \
        "BACKUP_DSN the right one, and has the gateway made its tables yet?)" >&2
    exit 1
fi
mv "$partial" "$final"
bytes="$(wc -c < "$final" | tr -d ' ')"
echo "backup written: $final ($bytes bytes)"

# Each step is chained with &&: `set -e` is off in a function whose failure is handled.
remove_old_dumps() {
    # -mtime +N: last changed more than N whole days ago. Only this script's own names are removed.
    find "$BACKUP_DIR" -maxdepth 1 -type f -name 'inferroute-*.dump' -mtime +"$((keep_days - 1))" -print -delete \
        | sed 's/^/removed, past the retention: /'
}

record_success() {
    # Renamed into place, so a scrape never reads half of it. World-readable: it says when, not what.
    mkdir -p "$(dirname "$BACKUP_METRICS_FILE")" \
        && cat > "$BACKUP_METRICS_FILE.partial" <<EOF \
        && chmod 644 "$BACKUP_METRICS_FILE.partial" \
        && mv "$BACKUP_METRICS_FILE.partial" "$BACKUP_METRICS_FILE"
# HELP inferroute_backup_last_success_timestamp_seconds When the last backup was written and read back (unix seconds).
# TYPE inferroute_backup_last_success_timestamp_seconds gauge
inferroute_backup_last_success_timestamp_seconds $(date -u +%s)
# HELP inferroute_backup_last_size_bytes The size of the last backup.
# TYPE inferroute_backup_last_size_bytes gauge
inferroute_backup_last_size_bytes $bytes
EOF
}

remove_old_dumps || echo "warning: could not remove the dumps past the retention: the disk will fill up" >&2
if [ -n "${BACKUP_METRICS_FILE:-}" ]; then
    record_success || echo "warning: the backup is good, but $BACKUP_METRICS_FILE could not be written: BackupStale will fire" >&2
fi
