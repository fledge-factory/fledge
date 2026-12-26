"""A trigger that starts a run on a schedule."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from fledge.builtin.github import api as github
from fledge.core import WorkItem
from fledge.triggers import Comment, Source

_SOURCE = Source(kind="cron.schedule", label="Schedule")

_FIELDS = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day of month", 1, 31),
    ("month", 1, 12),
    ("day of week", 0, 7),
)


def _parse_field(text: str, name: str, low: int, high: int) -> frozenset[int]:
    values: set[int] = set()
    for part in text.split(","):
        base, slash, step_text = part.partition("/")
        step = int(step_text) if slash else 1
        if step < 1:
            raise ValueError(f"step in the {name} field must be at least 1")
        if base == "*":
            start, end = low, high
        else:
            first, dash, last = base.partition("-")
            start = int(first)
            end = int(last) if dash else (high if slash else start)
        if not low <= start <= end <= high:
            raise ValueError(f"{part!r} is outside {low}-{high} in the {name} field")
        values.update(range(start, end + 1, step))
    return frozenset(values)


@dataclass(frozen=True)
class _Schedule:
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    any_day: bool
    any_weekday: bool

    @classmethod
    def parse(cls, text: str) -> "_Schedule":
        parts = text.split()
        if len(parts) != len(_FIELDS):
            raise ValueError(
                f"schedule must have five fields (minute hour day month weekday), "
                f"got {text!r}"
            )
        minutes, hours, days, months, weekdays = (
            _parse_field(part, name, low, high)
            for part, (name, low, high) in zip(parts, _FIELDS, strict=True)
        )
        return cls(
            minutes,
            hours,
            days,
            months,
            frozenset(day % 7 for day in weekdays),
            any_day=parts[2].startswith("*"),
            any_weekday=parts[4].startswith("*"),
        )

    def matches(self, moment: datetime) -> bool:
        if (
            moment.minute not in self.minutes
            or moment.hour not in self.hours
            or moment.month not in self.months
        ):
            return False
        day_ok = moment.day in self.days
        weekday_ok = (moment.weekday() + 1) % 7 in self.weekdays
        # Cron fires when either day field matches, unless one is a wildcard.
        if self.any_day or self.any_weekday:
            return day_ok and weekday_ok
        return day_ok or weekday_ok


def _minute(moment: datetime) -> datetime:
    return moment.replace(second=0, microsecond=0)


class CronTrigger:
    """Starts one run each time `schedule` (UTC) comes due while fledge is running.

    A run that falls due while fledge is down is skipped, and so is every
    occurrence but the latest if several fall due between two polls.
    """

    def __init__(self, schedule: str, repo: str) -> None:
        self._schedule = _Schedule.parse(schedule)
        self._repo = repo
        self._checked = _minute(datetime.now(UTC))
        self._due: datetime | None = None

    def continue_from(self, previous: "CronTrigger") -> None:
        """Resume where `previous` stopped, so a reload loses no time.

        A due time is kept even if the schedule changed: it came due under the
        schedule that was in force, and its run may not have been created yet.
        """
        self._checked = previous.checked
        self._due = previous.due

    @property
    def checked(self) -> datetime:
        return self._checked

    @property
    def due(self) -> datetime | None:
        return self._due

    def check(self) -> None:
        """Nothing outside fledge is involved, so there is nothing to check."""

    def poll(self) -> list[WorkItem]:
        end = _minute(datetime.now(UTC))
        while self._checked < end:
            self._checked += timedelta(minutes=1)
            if self._schedule.matches(self._checked):
                self._due = self._checked
        if self._due is None:
            return []
        return [
            WorkItem(
                external_id=self._due.isoformat(),
                title=f"Scheduled run at {self._due:%Y-%m-%d %H:%M} UTC",
                body="",
                url=None,
                repo_url=f"https://github.com/{self._repo}.git",
            )
        ]

    def poll_guidance(self, item_external_id: str, since: datetime) -> list[Comment]:  # noqa: ARG002 - the Trigger protocol fixes the signature
        return []


@dataclass(frozen=True)
class Cron:
    """Declares a CronTrigger in workflow code; see TriggerSpec.

    `schedule` is a five-field cron expression in UTC. The run works in the
    GitHub repository `repo` ("owner/name").
    """

    schedule: str
    repo: str

    def __post_init__(self) -> None:
        github.check_repo(self.repo)
        _Schedule.parse(self.schedule)

    @property
    def source(self) -> Source:
        return _SOURCE

    @property
    def description(self) -> str:
        return f"running on schedule {self.schedule} (UTC)"

    def start(self) -> CronTrigger:
        return CronTrigger(self.schedule, self.repo)
