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

from ..contracts import DryWindowPreset, HourlyPeriod
from ..util import format_local, get_zone, iso_utc, to_utc, utcnow

AFTERNOON_START_HOUR = 12
AFTERNOON_END_HOUR = 18
# Future-day planner: evaluate the daytime hours of one local calendar day.
PLANNER_START_HOUR = 8
PLANNER_END_HOUR = 20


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
    # Extended fields for custom presets. Defaults keep old callers/tests intact.
    duration_hours: int = 2
    pop_values: list[float] = field(default_factory=list)
    wind_max_mph: float | None = None
    temp_min_f: float | None = None
    temp_max_f: float | None = None
    eligible: bool = True
    rejections: list[str] = field(default_factory=list)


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
    preset_name: str = ""
    preset_limits: dict = field(default_factory=dict)
    # Future-day planner fields (defaults keep existing callers/tests intact).
    day_offset: int = 0
    target_date: date | None = None
    day_label: str = ""
    relative_day_label: str = ""
    forecast_covers_day: bool = True

    def to_dict(self) -> dict:
        data = asdict(self)
        data["requested_date"] = self.requested_date.isoformat()
        data["afternoon_date"] = self.afternoon_date.isoformat() if self.afternoon_date else None
        data["target_date"] = self.target_date.isoformat() if self.target_date else None
        return data


def relative_day_label(target: date, today: date) -> str:
    """Human label for how far ahead a date is (Today / Tomorrow / in N days)."""
    offset = (target - today).days
    if offset <= 0:
        return "Today"
    if offset == 1:
        return "Tomorrow"
    return f"in {offset} days"


def available_forecast_days(
    hourly: list[HourlyPeriod],
    timezone_name: str,
    now: datetime | None = None,
    *,
    hours_range: tuple[int, int] = (PLANNER_START_HOUR, PLANNER_END_HOUR),
) -> list[tuple[int, date, str]]:
    """List selectable planner days: Today plus future local dates with data.

    Today is always offered (offset 0) so the selector keeps the existing
    today behaviour. Future days appear only when the hourly feed has at least
    one period inside ``hours_range`` on that local calendar date.
    """
    now_utc = to_utc(now or utcnow())
    tz = get_zone(timezone_name)
    local_now = now_utc.astimezone(tz)
    today = local_now.date()
    slots = _period_by_slot(hourly, tz)
    start_hour, end_hour = int(hours_range[0]), int(hours_range[1])
    future_dates = sorted({
        d for (d, h) in slots
        if d > today and start_hour <= h < end_hour
    })
    choices: list[tuple[int, date, str]] = [(0, today, "Today")]
    for d in future_dates:
        offset = (d - today).days
        label = "Tomorrow" if offset == 1 else d.strftime("%a %b %d").replace(" 0", " ")
        choices.append((offset, d, label))
    return choices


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


def _find_legacy_two_hour_window(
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

    # Even before 6 PM, the remaining afternoon hours may not contain any
    # complete two-hour window (for example a missing rain-chance hour late in
    # the day). In that case evaluate the next afternoon with data and say so.
    if not used_next and afternoon_date == today and local_now.hour >= AFTERNOON_START_HOUR:
        has_complete_today = False
        for start_h in range(max(AFTERNOON_START_HOUR, local_now.hour), AFTERNOON_END_HOUR - 1):
            a = slots.get((today, start_h))
            b = slots.get((today, start_h + 1))
            if a is not None and b is not None and a.pop_percent is not None and b.pop_percent is not None:
                has_complete_today = True
                break
        if not has_complete_today:
            dates = sorted({
                d for (d, h) in slots
                if AFTERNOON_START_HOUR <= h < AFTERNOON_END_HOUR and d > today
            })
            if dates:
                afternoon_date = dates[0]
                used_next = True
                note_prefix = (
                    f"No complete two-hour window remains this afternoon ({today.strftime('%a %b %d')}) "
                    f"at {location_label} (local time {_clock(local_now)} {local_now.tzname() or ''}). "
                    f"MIST compared the next afternoon with data, {afternoon_date.strftime('%a %b %d')}. "
                )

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



# ---------------------------------------------------------------------------
# Custom-preset solver (Yard / Mowing, Dog Walk, Commute, custom)
# ---------------------------------------------------------------------------
def _fmt_limit(value: float | None, unit: str) -> str:
    return "unconstrained" if value is None else f"{value:g}{unit}"


def _preset_limits_text(preset: DryWindowPreset | None, duration: int) -> str:
    if preset is None:
        return f"{duration}-hour window; no extra wind or temperature limits"
    bits = [f"rain chance ≤ {preset.max_precip_prob:g}%"]
    bits.append("wind " + ("unconstrained" if preset.max_wind_mph is None else f"≤ {preset.max_wind_mph:g} mph"))
    if preset.min_temp_f is None and preset.max_temp_f is None:
        bits.append("temperature unconstrained")
    elif preset.min_temp_f is not None and preset.max_temp_f is not None:
        bits.append(f"temperature {preset.min_temp_f:g}–{preset.max_temp_f:g}°F")
    elif preset.min_temp_f is not None:
        bits.append(f"temperature ≥ {preset.min_temp_f:g}°F")
    else:
        bits.append(f"temperature ≤ {preset.max_temp_f:g}°F")
    bits.append(f"minimum duration {duration} hour{'s' if duration != 1 else ''}")
    return f"{preset.name}: " + ", ".join(bits)


def _find_with_preset(
    hourly: list[HourlyPeriod],
    location_label: str,
    timezone_name: str,
    now: datetime | None,
    *,
    source_url: str = "",
    source_id: str = "nws_hourly_forecast",
    preset: DryWindowPreset | None = None,
    include_next_afternoon: bool = True,
    hours_range: tuple[int, int] = (12, 18),
    min_duration_hours: int | None = None,
    mode: str = "live",
    target_date: date | None = None,
    day_offset: int = 0,
) -> DryWindowResult:
    """General solver: contiguous windows of ``min_duration_hours`` with a preset.

    Missing periods, rain chance, wind or temperature are never replaced with
    zero.  Windows rejected by the preset stay in ``candidates`` with
    ``eligible=False`` and an explicit reason, so the UI can explain the result.
    """
    now_utc = to_utc(now or utcnow())
    tz = get_zone(timezone_name)
    local_now = now_utc.astimezone(tz)
    today = local_now.date()
    slots = _period_by_slot(hourly, tz)
    start_hour, end_hour = int(hours_range[0]), int(hours_range[1])
    start_hour = max(0, min(23, start_hour))
    end_hour = max(start_hour + 1, min(24, end_hour))
    duration = int(min_duration_hours or (preset.min_duration_hours if preset else 2))
    duration = max(1, min(end_hour - start_hour, duration))
    preset_name = preset.name if preset is not None else ""
    limits = {
        "max_precip_prob": preset.max_precip_prob if preset else None,
        "max_wind_mph": preset.max_wind_mph if preset else None,
        "min_temp_f": preset.min_temp_f if preset else None,
        "max_temp_f": preset.max_temp_f if preset else None,
        "min_duration_hours": duration,
    }
    local_now_text = local_now.strftime("%a %b %d, %I:%M %p %Z").replace(" 0", " ")

    afternoon_date: date | None = today
    used_next = False
    note_prefix = ""
    is_future_day = False
    future_rel = ""
    if target_date is not None:
        afternoon_date = max(target_date, today)
        if afternoon_date > today:
            is_future_day = True
            future_rel = relative_day_label(afternoon_date, today)
            note_prefix = (
                f"Forecast for {afternoon_date.strftime('%a %b %d')} ({future_rel}). "
            )
    elif local_now.hour >= end_hour:
        dates = sorted({
            d for (d, h) in slots
            if start_hour <= h < end_hour and d > today
        }) if include_next_afternoon else []
        if not dates:
            return DryWindowResult(
                location_label=location_label, timezone=timezone_name, requested_date=today,
                afternoon_date=None, used_next_afternoon=False, status="no_afternoon_data", best=None,
                source_id=source_id, source_url=source_url, local_now=local_now_text,
                headline="No afternoon forecast periods available",
                explanation=(
                    f"This afternoon ({today.strftime('%a %b %d')}) has passed at {location_label} "
                    f"(local time {_clock(local_now)} {local_now.tzname() or ''}). "
                    "The forecast feed has no afternoon periods for a later day, so MIST cannot rank a window."
                ),
                preset_name=preset_name, preset_limits=limits,
            )
        afternoon_date = dates[0]
        used_next = True
        note_prefix = (
            f"This afternoon ({today.strftime('%a %b %d')}) has passed at {location_label} "
            f"(local time {_clock(local_now)} {local_now.tzname() or ''}). "
            f"MIST compared the next afternoon with data, {afternoon_date.strftime('%a %b %d')}. "
        )

    # Even before the end hour, today's remaining hours may hold no complete
    # window (for example a late deliberate missing hour). Then use the next
    # date with data in range and say so, instead of reporting no window at all.
    if (
        not used_next
        and target_date is None
        and include_next_afternoon
        and afternoon_date == today
        and local_now.hour >= start_hour
    ):
        def _has_complete_window_today() -> bool:
            for start_h in range(max(start_hour, local_now.hour), end_hour - duration + 1):
                ok = True
                for offset in range(duration):
                    p = slots.get((today, start_h + offset))
                    if p is None or p.pop_percent is None:
                        ok = False
                        break
                if ok:
                    return True
            return False

        if not _has_complete_window_today():
            dates = sorted({
                d for (d, h) in slots
                if start_hour <= h < end_hour and d > today
            })
            if dates:
                afternoon_date = dates[0]
                used_next = True
                note_prefix = (
                    f"No complete {duration}-hour window remains today ({today.strftime('%a %b %d')}) "
                    f"at {location_label} (local time {_clock(local_now)} {local_now.tzname() or ''}). "
                    f"MIST compared the next afternoon with data, {afternoon_date.strftime('%a %b %d')}. "
                )

    present_hours = {
        h for (d, h) in slots
        if d == afternoon_date and start_hour <= h < end_hour
    }
    if not present_hours:
        return DryWindowResult(
            location_label=location_label, timezone=timezone_name, requested_date=today,
            afternoon_date=afternoon_date, used_next_afternoon=False, status="no_afternoon_data", best=None,
            source_id=source_id, source_url=source_url, local_now=local_now_text,
            headline="No daytime forecast periods available" if is_future_day else "No afternoon forecast periods available",
            explanation=(
                f"The forecast feed has no hourly periods between {_hour_label(start_hour)} and "
                f"{_hour_label(end_hour)} local time for this location. MIST cannot rank a window without those periods."
            ),
            preset_name=preset_name, preset_limits=limits,
        )

    omitted: list[OmittedSlot] = []
    omitted_seen: set[str] = set()

    def add_omitted(label: str, reason: str) -> None:
        if label not in omitted_seen:
            omitted.append(OmittedSlot(label=label, reason=reason))
            omitted_seen.add(label)

    for h in range(start_hour, end_hour):
        if h not in present_hours:
            add_omitted(f"{_hour_label(h)}–{_hour_label(h + 1)}", "hourly period missing from the forecast feed")

    def window_label(start_h: int) -> str:
        last = start_h + duration - 1 if duration > 1 else start_h
        end_name = _hour_label(min(end_hour, start_h + duration)) if duration == 1 else _hour_label(last)
        return f"{_hour_label(start_h)}–{end_name}"

    candidates: list[WindowCandidate] = []
    for start_h in range(start_hour, end_hour - duration + 1):
        label = window_label(start_h)
        periods: list[HourlyPeriod] = []
        missing_hours: list[int] = []
        for offset in range(duration):
            h = start_h + offset
            p = slots.get((afternoon_date, h)) if afternoon_date else None
            if p is None:
                missing_hours.append(h)
            else:
                periods.append(p)
        if missing_hours:
            add_omitted(label, f"cannot compare: missing period for hour {', '.join(str(h) for h in missing_hours)}:00")
            continue
        start_local = to_utc(periods[0].start).astimezone(tz)
        end_local = to_utc(periods[-1].end).astimezone(tz)
        if afternoon_date == today and not used_next:
            current_hour = local_now.replace(minute=0, second=0, microsecond=0)
            if start_local < current_hour:
                add_omitted(label, "already started or passed at the current local time")
                continue
        missing_pop = [start_h + i for i, p in enumerate(periods) if p.pop_percent is None]
        if missing_pop:
            add_omitted(label, f"rain chance missing for hour {', '.join(str(h) for h in missing_pop)}:00")
            continue
        pops = [float(p.pop_percent) for p in periods]  # type: ignore[arg-type]
        max_pop = max(pops)
        mean_pop = sum(pops) / len(pops)
        rejections: list[str] = []

        if preset is not None and max_pop > preset.max_precip_prob + 1e-9:
            rejections.append(f"max rain chance {max_pop:g}% exceeds {preset.max_precip_prob:g}% limit")

        wind_max: float | None = None
        if preset is not None and preset.max_wind_mph is not None:
            winds = [p.wind_gust_mph if p.wind_gust_mph is not None else p.wind_speed_mph for p in periods]
            missing_wind = [start_h + i for i, w in enumerate(winds) if w is None]
            if missing_wind:
                rejections.append(
                    "wind speed missing for hour " + ", ".join(f"{h}:00" for h in missing_wind)
                    + f"; cannot confirm ≤ {preset.max_wind_mph:g} mph"
                )
            else:
                wind_max = max(float(w) for w in winds if w is not None)
                if wind_max > preset.max_wind_mph + 1e-9:
                    rejections.append(f"wind {wind_max:g} mph exceeds {preset.max_wind_mph:g} mph limit")

        temp_min: float | None = None
        temp_max: float | None = None
        if preset is not None and (preset.min_temp_f is not None or preset.max_temp_f is not None):
            temps = [p.temperature_f for p in periods]
            missing_temp = [start_h + i for i, t in enumerate(temps) if t is None]
            if missing_temp:
                rejections.append(
                    "temperature missing for hour " + ", ".join(f"{h}:00" for h in missing_temp)
                    + "; cannot confirm temperature range"
                )
            else:
                vals = [float(t) for t in temps if t is not None]
                temp_min, temp_max = min(vals), max(vals)
                if preset.min_temp_f is not None and temp_min < preset.min_temp_f - 1e-9:
                    rejections.append(f"temperature {temp_min:g}°F is below {preset.min_temp_f:g}°F")
                if preset.max_temp_f is not None and temp_max > preset.max_temp_f + 1e-9:
                    rejections.append(f"temperature {temp_max:g}°F is above {preset.max_temp_f:g}°F")

        eligible = not rejections
        if rejections:
            add_omitted(label, f"does not meet {preset.name if preset else 'preset'} limits: " + "; ".join(rejections))
        candidates.append(WindowCandidate(
            start_local=start_local,
            end_local=end_local,
            pop_first=pops[0],
            pop_second=pops[-1],
            max_pop=max_pop,
            mean_pop=mean_pop,
            start_key=iso_utc(periods[0].start) or "",
            end_key=iso_utc(periods[-1].end) or "",
            duration_hours=duration,
            pop_values=pops,
            wind_max_mph=wind_max,
            temp_min_f=temp_min,
            temp_max_f=temp_max,
            eligible=eligible,
            rejections=list(rejections),
        ))

    if not candidates:
        return DryWindowResult(
            location_label=location_label, timezone=timezone_name, requested_date=today,
            afternoon_date=afternoon_date, used_next_afternoon=used_next, status="no_complete_window",
            best=None, candidates=[], omitted=omitted, source_id=source_id, source_url=source_url,
            local_now=local_now_text,
            headline=f"No complete {duration}-hour window to compare",
            explanation=(
                note_prefix
                + f"MIST needs {duration} complete, contiguous hourly periods with rain-chance values. "
                "No such window exists in the available afternoon data. Missing hours are listed; they are not treated as 0%."
            ),
            used_period_keys=[], preset_name=preset_name, preset_limits=limits,
        )

    candidates.sort(key=lambda c: (c.max_pop, c.mean_pop, c.start_local))
    eligible_candidates = [c for c in candidates if c.eligible]
    day_label = (afternoon_date.strftime("%a %b %d") if afternoon_date else "").replace(" 0", " ")

    if not eligible_candidates:
        rejected_summary = "; ".join(
            f"{_clock(c.start_local)}–{_clock(c.end_local)}: " + "; ".join(c.rejections)
            for c in candidates
        )
        rejected_headline = (
            f"Forecast for {day_label} ({future_rel}): no {duration}-hour window meets {preset.name if preset else 'the selected'} limits"
            if is_future_day else
            f"No {duration}-hour window meets {preset.name if preset else 'the selected'} limits on {day_label}"
        )
        return DryWindowResult(
            location_label=location_label, timezone=timezone_name, requested_date=today,
            afternoon_date=afternoon_date, used_next_afternoon=used_next, status="no_matching_window",
            best=None, candidates=candidates, omitted=omitted, source_id=source_id, source_url=source_url,
            local_now=local_now_text,
            headline=rejected_headline,
            explanation=(
                note_prefix
                + f"Evaluated {len(candidates)} complete {duration}-hour window{'s' if len(candidates) != 1 else ''} "
                f"on {day_label} against {_preset_limits_text(preset, duration)}. None met all limits: "
                + rejected_summary + ". "
                + "MIST does not treat missing values as zero, and a forecast window is not a guarantee of dry conditions. "
                + "Source: NWS hourly forecast."
            ),
            used_period_keys=[], preset_name=preset_name, preset_limits=limits,
            day_offset=day_offset, target_date=afternoon_date,
            day_label=day_label, relative_day_label=future_rel or relative_day_label(afternoon_date, today) if afternoon_date else "",
            forecast_covers_day=True,
        )

    best = eligible_candidates[0]
    first_hour = best.start_local.hour
    used_keys: list[str] = []
    for offset in range(duration):
        h = (first_hour + offset) % 24
        period = slots.get((afternoon_date, h)) if afternoon_date else None
        if period is not None:
            key = iso_utc(period.start)
            if key:
                used_keys.append(key)

    window_text = f"{_clock(best.start_local)}–{_clock(best.end_local)}"
    if is_future_day:
        if preset is None:
            headline = f"Forecast for {day_label} ({future_rel}): lowest forecast rain chance {window_text}"
        else:
            headline = f"Forecast for {day_label} ({future_rel}): best {duration}-hour window for {preset.name}: {window_text}"
        subject = f"{preset.name} limits" if preset is not None else "lowest forecast rain chance"
    elif preset is None:
        headline = f"Lowest forecast rain chance: {window_text} on {day_label}"
        subject = "lowest forecast rain chance"
    else:
        headline = f"Lowest forecast rain chance — best {duration}-hour window for {preset.name}: {window_text} on {day_label}"
        subject = f"{preset.name} limits"
    pops_text = ", ".join(
        f"{pop:g}% at {_hour_label((first_hour + i) % 24)}" for i, pop in enumerate(best.pop_values or [best.pop_first, best.pop_second])
    )
    explanation = (
        note_prefix
        + f"Evaluated {len(candidates)} complete {duration}-hour window{'s' if len(candidates) != 1 else ''} on {day_label} "
        + (f"against {_preset_limits_text(preset, duration)}. " if preset is not None else ". ")
        + f"Selected {window_text} with hourly rain chances: {pops_text}. "
        + (f"The selected window meets the {subject}. " if preset is not None else "")
        + "This is the lowest forecast rain chance, not a guarantee of dry conditions. "
        + "MIST does not multiply or add these percentages into a multi-hour chance."
    )
    if best.wind_max_mph is not None:
        explanation += f" Maximum wind/gust in the window: {best.wind_max_mph:g} mph."
    if best.temp_min_f is not None or best.temp_max_f is not None:
        lo = "—" if best.temp_min_f is None else f"{best.temp_min_f:g}°F"
        hi = "—" if best.temp_max_f is None else f"{best.temp_max_f:g}°F"
        explanation += f" Temperature range in the window: {lo} to {hi}."
    if omitted:
        explanation += " Omitted: " + "; ".join(f"{o.label} ({o.reason})" for o in omitted) + "."
    ties = [
        c for c in eligible_candidates
        if c.max_pop == best.max_pop and c.mean_pop == best.mean_pop and c is not best
    ]
    if ties:
        explanation += " Tied on both rain-chance measures; the earliest local start wins."
    explanation += " Source: NWS hourly forecast."
    if mode and mode != "live":
        explanation += f" Data mode: {mode}."
    return DryWindowResult(
        location_label=location_label, timezone=timezone_name, requested_date=today,
        afternoon_date=afternoon_date, used_next_afternoon=used_next, status="best", best=best,
        candidates=candidates, omitted=omitted, source_id=source_id, source_url=source_url,
        headline=headline, explanation=explanation, local_now=local_now_text,
        used_period_keys=used_keys, preset_name=preset_name, preset_limits=limits,
        day_offset=day_offset, target_date=afternoon_date,
        day_label=day_label, relative_day_label=(future_rel or relative_day_label(afternoon_date, today)) if afternoon_date else "",
        forecast_covers_day=True,
    )


def find_window_for_day(
    hourly: list[HourlyPeriod],
    location_label: str,
    timezone_name: str,
    now: datetime | None = None,
    *,
    day_offset: int = 0,
    source_url: str = "",
    source_id: str = "nws_hourly_forecast",
    mode: str = "live",
    preset: DryWindowPreset | None = None,
    hours_range: tuple[int, int] = (PLANNER_START_HOUR, PLANNER_END_HOUR),
    min_duration_hours: int | None = None,
) -> DryWindowResult:
    """Plan one local calendar day at ``day_offset`` days from today.

    The planner evaluates the daytime hours ``hours_range`` (08:00–20:00 local
    by default) of the target date using the same ranking rules as the today
    solver (lowest max rain chance, then lowest mean, then earliest start),
    with the same preset limits and honest omission of missing hours. A day
    with no hourly periods in that range returns ``day_not_covered``; MIST
    never invents a window for a day the forecast does not cover.
    """
    offset = max(0, int(day_offset or 0))
    now_utc = to_utc(now or utcnow())
    tz = get_zone(timezone_name)
    local_now = now_utc.astimezone(tz)
    today = local_now.date()
    target = today + timedelta(days=offset)
    slots = _period_by_slot(hourly, tz)
    start_hour, end_hour = int(hours_range[0]), int(hours_range[1])
    start_hour = max(0, min(23, start_hour))
    end_hour = max(start_hour + 1, min(24, end_hour))
    covered_dates = sorted({d for (d, h) in slots if start_hour <= h < end_hour})
    day_label = target.strftime("%a %b %d").replace(" 0", " ")
    rel = relative_day_label(target, today)
    duration = int(min_duration_hours or (preset.min_duration_hours if preset else 2))
    limits = {
        "max_precip_prob": preset.max_precip_prob if preset else None,
        "max_wind_mph": preset.max_wind_mph if preset else None,
        "min_temp_f": preset.min_temp_f if preset else None,
        "max_temp_f": preset.max_temp_f if preset else None,
        "min_duration_hours": duration,
    }
    local_now_text = local_now.strftime("%a %b %d, %I:%M %p %Z").replace(" 0", " ")
    if target not in covered_dates:
        if covered_dates:
            first_cov = covered_dates[0].strftime("%a %b %d").replace(" 0", " ")
            last_cov = covered_dates[-1].strftime("%a %b %d").replace(" 0", " ")
            covers_text = (
                f"It covers {first_cov}." if first_cov == last_cov else f"It covers {first_cov} through {last_cov}."
            )
        else:
            covers_text = "The feed has no hourly periods in the daytime range."
        return DryWindowResult(
            location_label=location_label, timezone=timezone_name, requested_date=today,
            afternoon_date=None, used_next_afternoon=False, status="day_not_covered", best=None,
            source_id=source_id, source_url=source_url, local_now=local_now_text,
            headline=f"Forecast does not cover {day_label}",
            explanation=(
                f"The hourly forecast for {location_label} does not include {day_label} ({rel}). "
                + covers_text
                + " MIST does not invent a window for a day without forecast data."
            ),
            preset_name=preset.name if preset is not None else "", preset_limits=limits,
            day_offset=offset, target_date=target, day_label=day_label, relative_day_label=rel,
            forecast_covers_day=False,
        )
    result = _find_with_preset(
        hourly, location_label, timezone_name, now,
        source_url=source_url, source_id=source_id, preset=preset,
        include_next_afternoon=True, hours_range=(start_hour, end_hour),
        min_duration_hours=min_duration_hours, mode=mode,
        target_date=target, day_offset=offset,
    )
    result.day_offset = offset
    result.target_date = target
    result.day_label = day_label
    result.relative_day_label = rel
    result.forecast_covers_day = True
    return result


def find_driest_two_hour_window(
    hourly: list[HourlyPeriod],
    location_label: str,
    timezone_name: str,
    now: datetime | None = None,
    *,
    source_url: str = "",
    source_id: str = "nws_hourly_forecast",
    mode: str = "live",
    preset: DryWindowPreset | None = None,
    include_next_afternoon: bool = True,
    hours_range: tuple[int, int] = (12, 18),
    min_duration_hours: int | None = None,
) -> DryWindowResult:
    """Find the driest compliant afternoon window.

    With no preset and default two-hour settings this returns the original
    deterministic ranking unchanged.  A ``DryWindowPreset`` adds rain, wind and
    temperature limits plus an arbitrary contiguous minimum duration.
    """
    unconstrained = (
        preset is None
        and include_next_afternoon is True
        and tuple(hours_range) == (AFTERNOON_START_HOUR, AFTERNOON_END_HOUR)
        and (min_duration_hours is None or int(min_duration_hours) == 2)
    )
    if unconstrained:
        return _find_legacy_two_hour_window(
            hourly, location_label, timezone_name, now,
            source_url=source_url, source_id=source_id,
        )
    return _find_with_preset(
        hourly, location_label, timezone_name, now,
        source_url=source_url, source_id=source_id, preset=preset,
        include_next_afternoon=include_next_afternoon, hours_range=hours_range,
        min_duration_hours=min_duration_hours, mode=mode,
    )
