"""UsageRow.storable(): the copy of a refused usage row that Postgres can keep, and rows read back from the outbox."""
import pytest

from app.gateway.usage_row import REPLACEMENT_CHARACTER, TEXT_COLUMN_WIDTHS, UsageRow


def test_a_row_postgres_can_keep_is_left_as_it_is():
    row = UsageRow("t_1", "anthropic", "claude-sonnet-5-5", 10, 2, metadata={"campaign": "q4"})
    assert row.storable() == (row, [])


def test_text_postgres_cannot_keep_is_replaced_and_cut_to_its_column():
    row = UsageRow("t_1", "vllm", "m" * 200, 1000, 200, cost_usd=0.004, requested_model="a\x00b",
                   metadata={"camp\ud800aign": "q4\x00"})
    storable, changed = row.storable()
    assert changed == ["metadata", "model", "requested_model"]
    assert storable.model == "m" * TEXT_COLUMN_WIDTHS["model"]
    assert storable.requested_model == f"a{REPLACEMENT_CHARACTER}b"
    assert storable.metadata == {f"camp{REPLACEMENT_CHARACTER}aign": f"q4{REPLACEMENT_CHARACTER}"}
    # The record itself is kept: who, how much and what it cost.
    assert (storable.sanitized, storable.input_tokens, storable.output_tokens, storable.cost_usd) == \
        (True, 1000, 200, 0.004)
    assert row.sanitized is False  # the original is unchanged


def test_a_row_survives_the_outbox_round_trip():
    row = UsageRow("t_1", "openai", "gpt-4o-mini", 5, 1, cost_usd=None, request_id="req_1",
                   metadata={"run_id": "r1"})
    assert UsageRow.from_outbox(row.to_outbox()) == row


def test_a_row_an_earlier_build_kept_as_insert_values_maps_onto_its_fields():
    args = ["t_1", "openai", "gpt-4o", 100, 10, 110, None, True, "cache:exact", "trace1", "req_1", "key1", "auto",
            40, 5, "length", '{"campaign": "q4"}', None]
    row = UsageRow.from_earlier_outbox(args, "2026-12-24T09:30:00+00:00")
    assert row == UsageRow(tenant_id="t_1", provider="openai", model="gpt-4o", input_tokens=100, output_tokens=10,
                           cost_usd=None, cache_hit=True, routing_decision="cache:exact", trace_id="trace1",
                           request_id="req_1", key_id="key1", requested_model="auto", cache_read_tokens=40,
                           cache_write_tokens=5, finish_reason="length", metadata={"campaign": "q4"},
                           row_id=row.row_id)
    # Derived from the line: a replay of it cut off after its INSERT still writes it once.
    assert UsageRow.from_earlier_outbox(args, "2026-12-24T09:30:00+00:00").row_id == row.row_id
    assert UsageRow.from_earlier_outbox(args, "2026-12-24T09:31:00+00:00").row_id != row.row_id
    with pytest.raises(TypeError):
        UsageRow.from_earlier_outbox(args[:17], "2026-12-24T09:30:00+00:00")
