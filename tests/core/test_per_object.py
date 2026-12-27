"""once_per_object: an answer is worked out once per object, and never outlives or outgrows it."""
import gc

import pytest
from pydantic import BaseModel

from app.core.per_object import once_per_object


class Asked(BaseModel):
    text: str


@pytest.fixture
def measured():
    calls = []

    @once_per_object
    def measure(obj: Asked, *, times: int = 1) -> int:
        calls.append((obj.text, times))
        if not obj.text:
            raise ValueError("nothing to measure")
        return len(obj.text) * times

    measure.calls = calls
    return measure


def test_the_same_object_is_worked_out_once_per_options(measured):
    asked = Asked(text="abc")
    assert [measured(asked), measured(asked), measured(asked, times=2), measured(asked, times=2)] == [3, 3, 6, 6]
    assert measured.calls == [("abc", 1), ("abc", 2)]


def test_a_changed_copy_and_an_equal_object_get_their_own_answer(measured):
    asked = Asked(text="abc")
    measured(asked)
    assert measured(asked.model_copy(update={"text": "abcdef"})) == 6
    assert measured(Asked(text="abc")) == 3
    assert len(measured.calls) == 3


def test_nothing_is_kept_for_an_object_that_is_gone(measured):
    kept = measured.__closure__[[c for c in measured.__code__.co_freevars].index("kept")].cell_contents
    for length in range(1, 200):  # ids are reused between them: each must still get its own answer
        assert measured(Asked(text="x" * length)) == length
    gc.collect()
    assert kept == {}


def test_a_failure_is_not_remembered(measured):
    asked = Asked(text="")
    for _ in range(2):
        with pytest.raises(ValueError):
            measured(asked)
    assert len(measured.calls) == 2
