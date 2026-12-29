# Secrets of the alert receivers

Git ignores every file here but this one. `ops/deploy/compose.yml` and `docker-compose.yml` mount the folder, read
only, at `/etc/alertmanager/secrets`. It may stay empty: Alertmanager starts all the same, and sends nowhere.

One secret a file, and nothing else in it. The names are yours: `ops/alertmanager/alertmanager.yml` says which file each
receiver reads. Its examples use:

| File | What it holds |
|---|---|
| `slack_url` | the URL of a Slack incoming webhook (`api_url_file`) |
| `pagerduty_key` | the routing key of a PagerDuty integration (`routing_key_file`) |
| `watchdog_url` | the URL the dead man's switch gave you (`url_file`) |
| `smtp_password` | the password of the mail account of the second way (`auth_password_file`) |

Alertmanager runs as user 65534 and must be able to read them: `chown 65534 <file>; chmod 400 <file>`, or mode 644 in a
checkout that only you can enter. A new value is read with the next alert, without a restart; a change to
`alertmanager.yml` needs one. Then send a test alert to each receiver (OPERATIONS.md, "Alerts").
