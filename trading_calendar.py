import pandas as pd
from config import NSE_HOLIDAYS_2026

# Pre-parse holiday dates for fast lookup
_NSE_HOLIDAYS = set(pd.to_datetime(d).date() for d in NSE_HOLIDAYS_2026)

def is_trading_day(dt):
    """Check if a given date is a valid NSE trading day (not weekend, not holiday)."""
    if dt.weekday() > 4:  # Saturday=5, Sunday=6
        return False
    if dt.date() in _NSE_HOLIDAYS:
        return False
    return True

def next_trading_day(dt):
    """Advance a datetime to the next valid NSE trading day."""
    dt += pd.Timedelta(days=1)
    while not is_trading_day(dt):
        dt += pd.Timedelta(days=1)
    return dt

def map_steps_to_time(last_timestamp, steps):
    """
    Convert a number of future hourly steps into an actual NSE trading timestamp.
    Skips weekends AND NSE holidays.
    """
    if steps is None:
        return "N/A"
    if steps == 0:
        return "IMMEDIATELY NOW"
    
    t = pd.to_datetime(last_timestamp)
    for _ in range(steps):
        t += pd.Timedelta(hours=1)
        if t.hour > 15 or (t.hour == 15 and t.minute > 15):
            t = next_trading_day(t)
            t = t.replace(hour=9, minute=15)
        if not is_trading_day(t):
            t = next_trading_day(t)
            t = t.replace(hour=9, minute=15)
    
    day_name = t.strftime('%a')
    return t.strftime(f'%b %d ({day_name}) at %H:%M')
