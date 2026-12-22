from datetime import UTC, datetime, timedelta

import pytest

from fledge.builtin.triggers import Cron
from fledge.builtin.triggers.cron import CronTrigger, _Schedule
from fledge.triggers import Trigger


def at(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.mark.parametrize(
    ("schedule", "moment", "expected"),
    [
        ("* * * * *", at(2026, 1, 1, 0, 0), True),
        ("30 6 * * *", at(2026, 1, 1, 6, 30), True),
        ("30 6 * * *", at(2026, 1, 1, 6, 31), False),
        ("*/15 * * * *", at(2026, 1, 1, 3, 45), True),
        ("*/15 * * * *", at(2026, 1, 1, 3, 40), False),
        ("0 9-17 * * *", at(2026, 1, 1, 17, 0), True),
        ("0 9-17 * * *", at(2026, 1, 1, 18, 0), False),
        ("0 0 1,15 * *", at(2026, 3, 15, 0, 0), True),
        ("0 0 * * 1", at(2026, 12, 21, 0, 0), True),
        ("0 0 * * 1", at(2026, 12, 22, 0, 0), False),
        ("0 0 * * 7", at(2026, 12, 20, 0, 0), True),
        ("0 0 13 * 5", at(2026, 12, 13, 0, 0), True),
        ("0 0 13 * 5", at(2026, 12, 18, 0, 0), True),
        ("0 0 13 * 5", at(2026, 12, 14, 0, 0), False),
    ],
)
def test_schedule_matches(schedule: str, moment: datetime, expected: bool) -> None:
    assert _Schedule.parse(schedule).matches(moment) is expected


@pytest.mark.parametrize(
    "schedule", ["* * * *", "60 * * * *", "* 24 * * *", "*/0 * * * *", "a * * * *"]
)
def test_bad_schedule_is_rejected(schedule: str) -> None:
    with pytest.raises(ValueError, match=r"five fields|outside|step|invalid literal"):
        Cron(schedule=schedule, repo="acme/widgets")


def test_bad_repo_is_rejected() -> None:
    with pytest.raises(ValueError, match="owner/name"):
        Cron(schedule="* * * * *", repo="nope")


def test_spec_starts_a_trigger() -> None:
    assert isinstance(Cron(schedule="* * * * *", repo="a/b").start(), Trigger)


def test_poll_returns_the_latest_due_slot_with_a_stable_id() -> None:
    trigger = CronTrigger("* * * * *", "acme/widgets")
    assert trigger.poll() == []
    trigger._checked -= timedelta(minutes=3)
    (item,) = trigger.poll()
    assert item.repo_url == "https://github.com/acme/widgets.git"
    assert trigger.poll() == [item]


def test_poll_is_empty_until_the_schedule_comes_due() -> None:
    trigger = CronTrigger("0 0 1 1 *", "acme/widgets")
    trigger._checked -= timedelta(minutes=10)
    assert trigger.poll() == []
