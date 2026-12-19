"""Deterministic dry-window calculation.

Rules, fixed in code:
  * Compare only complete two-hour afternoon windows: both hourly periods exist.
  * Rank by lowest maximum hourly precipitation probability, then lowest mean,
    then earliest local start.
  * Never add or average hourly probabilities into a made-up two-hour chance.
  * Say "lowest forecast rain chance", never "guaranteed dry".
  * If today's afternoon has passed, evaluate the next afternoon that has data
    and say so explicitly.
  * Show omitted hours and why.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta

from ..contracts import HourlyPeriod
from ..util import format_local, get_zone, iso_utc, to_utc, utcnow

AFTERNOON_START_HOUR = 12
AFTERNOON_END_HOUR = 18


@dataclass
class WindowCandidate:
    start_local: datetime
    end_local: datetime
    pop_first: float
    pop_second: float
    max_pop: float
    mean_pop: float
    start_key: str
    end_key: str


@dataclass
class OmittedSlot:
    label: str
    reason: str


@dataclass
class DryWindowResult:
    location_label: str
    timezone: str
    requested_date: date
    afternoon_date: date | None
    used_next_afternoon: bool
    status: str                     # best | no_complete_window | no_afternoon_data
    best: WindowCandidate | None
    candidates: list[WindowCandidate] = field(default_factory=list)
    omitted: list[OmittedSlot] = field(default_factory=list)
    source_id: str = "nws_hourly_forecast"
    source_url: str = ""
    headline: str = ""
    explanation: str = ""
    local_now: str = ""
    used_period_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["requested_date"] = self.requested_date.isoformat()
        data["afternoon_date"] = self.afternoon_date.isoformat() if self.afternoon_date else None
        return data


def _hour_label(hour: int) -> str:
    suffix = "AM" if hour < 12 else "PM"
    h = hour % 12 or 12
    return f"{h} {suffix}"


def _clock(dt: datetime) -> str:
    return dt.strftime("%I:%M %p").lstrip("0")


def _period_by_slot(hourly: list[HourlyPeriod], tz) -> dict[tuple[date, int], HourlyPeriod]:
    slots: dict[tuple[date, int], HourlyPeriod] = {}
    for period in hourly:
        local = to_utc(period.start).astimezone(tz)
        slots[(local.date(), local.hour)] = period
    return slots


def find_driest_two_hour_window(
    hourly: list[HourlyPeriod],
    location_label: str,
    timezone_name: str,
    now: datetime | None = None,
    *,
    source_url: str = "",
    source_id: str = "nws_hourly_forecast",
) -> DryWindowResult:
    now_utc = to_utc(now or utcnow())
    tz = get_zone(timezone_name)
    local_now = now_utc.astimezone(tz)
    today = local_now.date()
    slots = _period_by_slot(hourly, tz)

    afternoon_date: date | None = today
    used_next = False
    note_prefix = ""

    if local_now.hour >= AFTERNOON_END_HOUR:
        # Today's afternoon is over. Find the next local date that has at least
        # one afternoon period in the feed. Do not pretend it is still today.
        dates = sorted({d for (d, h) in slots if AFTERNOON_START_HOUR <= h < AFTERNOON_END_HOUR and d > today})
        if not dates:
            return DryWindowResult(
                location_label=location_label,
                timezone=timezone_name,
                requested_date=today,
                afternoon_date=None,
                used_next_afternoon=False,
                status="no_afternoon_data",
                best=None,
                source_id=source_id,
                source_url=source_url,
                local_now=local_now.strftime("%a %b %d, %I:%M %p %Z").replace(" 0", " "),
                headline="No afternoon forecast periods available",
                explanation=(
                    f"This afternoon ({today.strftime('%a %b %d')}) has passed at {location_label} "
                    f"(local time {_clock(local_now)} {local_now.tzname() or ''}). "
                    "The forecast feed has no afternoon periods for a later day, so MIST cannot rank a two-hour window."
                ).replace("  ", " "),
            )
        afternoon_date = dates[0]
        used_next = True
        note_prefix = (
            f"This afternoon ({today.strftime('%a %b %d')}) has passed at {location_label} "
            f"(local time {_clock(local_now)} {local_now.tzname() or ''}). "
            f"MIST compared the next afternoon with data, {afternoon_date.strftime('%a %b %d')}. "
        )

    if local_now.hour < AFTERNOON_START_HOUR and afternoon_date == today:
        note_prefix = ""

    # Which afternoon hours exist at all?
    present_hours = {
        h for (d, h) in slots
        if d == afternoon_date and AFTERNOON_START_HOUR <= h < AFTERNOON_END_HOUR
    }
    if not present_hours and not used_next:
        return DryWindowResult(
            location_label=location_label,
            timezone=timezone_name,
            requested_date=today,
            afternoon_date=afternoon_date,
            used_next_afternoon=False,
            status="no_afternoon_data",
            best=None,
            source_id=source_id,
            source_url=source_url,
            local_now=local_now.strftime("%a %b %d, %I:%M %p %Z"),
            headline="No afternoon forecast periods available",
            explanation=(
                "The forecast feed has no hourly periods between 12 PM and 6 PM local time for this location. "
                "MIST cannot rank a two-hour window without those periods."
            ),
        )

    omitted: list[OmittedSlot] = []
    omitted_seen: set[str] = set()

    def add_omitted(label: str, reason: str) -> None:
        if label not in omitted_seen:
            omitted.append(OmittedSlot(label=label, reason=reason))
            omitted_seen.add(label)

    for h in range(AFTERNOON_START_HOUR, AFTERNOON_END_HOUR):
        if h not in present_hours:
            add_omitted(
                f"{_hour_label(h)}–{_hour_label(h + 1)}",
                "hourly period missing from the forecast feed",
            )

    candidates: list[WindowCandidate] = []
    for start_h in range(AFTERNOON_START_HOUR, AFTERNOON_END_HOUR - 1):
        end_h = start_h + 1
        a = slots.get((afternoon_date, start_h)) if afternoon_date else None
        b = slots.get((afternoon_date, end_h)) if afternoon_date else None
        label = f"{_hour_label(start_h)}–{_hour_label(end_h)}"
        if a is None or b is None:
            missing = [str(h) for h, p in ((start_h, a), (end_h, b)) if p is None]
            add_omitted(label, f"cannot compare: missing period for hour {', '.join(missing)}:00")
            continue
        start_local = to_utc(a.start).astimezone(tz)
        end_local = to_utc(b.end).astimezone(tz)
        # For today's remaining afternoon, drop windows that have already started.
        if afternoon_date == today and not used_next:
            current_hour = local_now.replace(minute=0, second=0, microsecond=0)
            if start_local < current_hour:
                add_omitted(label, "already started or passed at the current local time")
                continue
        if a.pop_percent is None or b.pop_percent is None:
            missing = [str(h) for h, p in ((start_h, a), (end_h, b)) if p.pop_percent is None]
            add_omitted(label, f"rain chance missing for hour {', '.join(missing)}:00")
            continue
        first = float(a.pop_percent)
        second = float(b.pop_percent)
        candidates.append(
            WindowCandidate(
                start_local=start_local,
                end_local=end_local,
                pop_first=first,
                pop_second=second,
                max_pop=max(first, second),
                mean_pop=(first + second) / 2.0,
                start_key=iso_utc(a.start) or "",
                end_key=iso_utc(b.end) or "",
            )
        )

    if not candidates:
        return DryWindowResult(
            location_label=location_label,
            timezone=timezone_name,
            requested_date=today,
            afternoon_date=afternoon_date,
            used_next_afternoon=used_next,
            status="no_complete_window",
            best=None,
            candidates=[],
            omitted=omitted,
            source_id=source_id,
            source_url=source_url,
            local_now=local_now.strftime("%a %b %d, %I:%M %p %Z"),
            headline="No complete two-hour window to compare",
            explanation=(
                note_prefix
                + "MIST needs two complete, contiguous hourly periods with rain-chance values. "
                "No such window exists in the available afternoon data. Missing hours are listed; they are not treated as 0%."
            ),
            used_period_keys=[],
        )

    candidates.sort(key=lambda c: (c.max_pop, c.mean_pop, c.start_local))
    best = candidates[0]

    # Keep the feed's original periods for highlighting, in start order.
    first_period = slots.get((afternoon_date, best.start_local.hour))
    second_period = slots.get((afternoon_date, (best.start_local.hour + 1) % 24))
    used_keys = [iso_utc(p.start) for p in (first_period, second_period) if p is not None]
    used_keys = [k for k in used_keys if k]

    day_label = best.start_local.strftime("%a %b %d").replace(" 0", " ")
    window_text = f"{_clock(best.start_local)}–{_clock(best.end_local)}"
    headline = f"Lowest forecast rain chance: {window_text} on {day_label}"
    first_label = _hour_label(best.start_local.hour)
    second_label = _hour_label((best.start_local.hour + 1) % 24)
    explanation = (
        note_prefix
        + f"Compared {len(candidates)} complete two-hour window{'s' if len(candidates) != 1 else ''} on {day_label}. "
        + f"Hourly rain chances: {best.pop_first:g}% at {first_label} and {best.pop_second:g}% at {second_label}. "
        + "This is the lowest forecast rain chance, not a guarantee of dry conditions. "
        + "MIST does not multiply or add these percentages into a two-hour chance."
    )
    if omitted:
        explanation += " Omitted: " + "; ".join(f"{o.label} ({o.reason})" for o in omitted) + "."
    ties = [c for c in candidates if c.max_pop == best.max_pop and c.mean_pop == best.mean_pop and c is not best]
    if ties:
        explanation += " Tied on both rain-chance measures; the earliest local start wins."
    explanation += " Source: NWS hourly forecast."

    return DryWindowResult(
        location_label=location_label,
        timezone=timezone_name,
        requested_date=today,
        afternoon_date=afternoon_date,
        used_next_afternoon=used_next,
        status="best",
        best=best,
        candidates=candidates,
        omitted=omitted,
        source_id=source_id,
        source_url=source_url,
        headline=headline,
        explanation=explanation,
        local_now=local_now.strftime("%a %b %d, %I:%M %p %Z"),
        used_period_keys=used_keys,
    )
