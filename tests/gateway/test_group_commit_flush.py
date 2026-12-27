"""flush() returns once every line is written, the group under way included: close() closes the file next."""
import threading

from app.gateway.group_commit import GroupCommit


def test_flush_waits_for_the_group_being_written():
    started, go = threading.Event(), threading.Event()
    written: list[str] = []

    def write(lines: list[str]) -> None:
        started.set()
        go.wait(60)
        written.extend(lines)

    commits = GroupCommit(write, "flush-test")
    commits.submit("a line")
    assert started.wait(60)  # taken by the thread: nothing is waiting to be handed over any more
    flushing = threading.Thread(target=commits.flush)
    flushing.start()
    flushing.join(0.3)  # long enough for a flush that waits for nothing to be over
    assert flushing.is_alive() and written == []
    go.set()
    flushing.join(60)
    assert not flushing.is_alive() and written == ["a line"]
