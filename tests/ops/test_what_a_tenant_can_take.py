"""OPERATIONS.md's "What one tenant can take" names every Postgres table the code has (SEC-T1).

Four reviews in a row found one more place that one tenant could fill for all the others. A new
Postgres table fails here until the runbook says what bounds it.
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNBOOK = (REPO / "OPERATIONS.md").read_text()
SECTION = RUNBOOK[RUNBOOK.index("## What one tenant can take\n"):RUNBOOK.index("## Alerts\n")]


def test_every_postgres_table_is_there():
    tables = set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", (REPO / "app/core/database.py").read_text()))
    assert len(tables) >= 13
    assert not {table for table in tables - {"schema_migrations"} if f"`{table}`" not in SECTION}


def test_the_code_it_points_at_exists():
    paths = set(re.findall(r"`(app/[\w/.]+)`", SECTION))
    assert len(paths) >= 15 and not {path for path in paths if not (REPO / path).exists()}
