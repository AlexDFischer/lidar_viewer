"""Convert absolute LAS GPS timestamps to UTC for display."""
from bisect import bisect_right
from datetime import datetime, timedelta
import math

GPS_EPOCH = datetime(1980, 1, 6)

# Effective UTC dates from https://data.iana.org/time-zones/data/leap-seconds.list.
# GPS started at UTC's offset on 1980-01-06, so count only later leap seconds.
LEAP_DATES = (
    '1981-07-01', '1982-07-01', '1983-07-01', '1985-07-01', '1988-01-01',
    '1990-01-01', '1991-01-01', '1992-07-01', '1993-07-01', '1994-07-01',
    '1996-01-01', '1997-07-01', '1999-01-01', '2006-01-01', '2009-01-01',
    '2012-07-01', '2015-07-01', '2017-01-01',
)
LEAP_THRESHOLDS = tuple(
    (datetime.fromisoformat(date) - GPS_EPOCH).days * 86400 + offset
    for offset, date in enumerate(LEAP_DATES, start=1)
)


def format_gps_time(value, offset):
    if not math.isfinite(value) or value == 0:
        return 'Unavailable'
    if offset is None:
        return 'Unavailable (no absolute GPS time)'
    seconds = math.floor(value) + offset
    if seconds < 0:
        return 'Unavailable'
    # The inserted leap second is one GPS second before the effective date.
    leap_count = bisect_right(LEAP_THRESHOLDS, seconds)
    in_leap_second = (leap_count < len(LEAP_THRESHOLDS)
                      and LEAP_THRESHOLDS[leap_count] == seconds + 1)
    try:
        utc = GPS_EPOCH + timedelta(seconds=seconds - leap_count - in_leap_second)
    except OverflowError:
        return 'Unavailable'
    if in_leap_second:
        return utc.strftime('%Y-%m-%d %H:%M:60')
    return utc.strftime('%Y-%m-%d %H:%M:%S')
