#!/usr/bin/env bash
# The nightly logical backup of InferRoute's Postgres (OP-11): one pg_dump, kept 30 days.
#
#   BACKUP_DSN=postgresql://backup@db:5432/inferroute BACKUP_DIR=/backups ops/backup/pg_backup.sh
#
# Run it once a night from cron or a scheduled job, as a role that can read every table. Put the
# password in PGPASSWORD or a ~/.pgpass file (PGPASSFILE), never in the DSN: a DSN on a command
# line shows in `ps`. Copy BACKUP_DIR off the database host (object storage with its own
# retention); a dump on the same disk as the database dies with it.
#
# - The dump is pg_dump's custom format (compressed; pg_restore can restore one table from it).
# - It is written under a temporary name and renamed only once pg_restore has read all of it,
#   every table's data included (into /dev/null), so a dump cut short (a full disk, a lost
#   connection) never looks like a backup. `pg_restore --list` would not do: it reads only the
#   table of contents at the front, and passes a dump cut off halfway through its data.
# - Dumps older than BACKUP_KEEP_DAYS (30) are removed after a new one is in place; nothing else
#   in BACKUP_DIR is touched.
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

"$PG_DUMP" --format=custom --no-owner --file "$partial" "$BACKUP_DSN"
"$PG_RESTORE" --file=/dev/null "$partial"  # readable to its end, or this backup failed
mv "$partial" "$final"
echo "backup written: $final ($(wc -c < "$final" | tr -d ' ') bytes)"

# -mtime +N: last changed more than N whole days ago. Only this script's own names are removed.
find "$BACKUP_DIR" -maxdepth 1 -type f -name 'inferroute-*.dump' -mtime +"$((keep_days - 1))" -print -delete \
    | sed 's/^/removed, past the retention: /'
