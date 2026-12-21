#!/usr/bin/env python3
"""Fetch daily Top 15 TSE gainers and losers across EWJ + Nikkei 225."""

from __future__ import annotations

import argparse
import csv
import io
import logging
import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
EWJ_CSV = BASE_DIR / "EWJ_holdings.csv"
NIKKEI_CSV = BASE_DIR / "nikkei225.csv"
UNIVERSE_CSV = BASE_DIR / "universe.csv"
OUTPUT_MD = BASE_DIR / "latest_movers.md"

JST = ZoneInfo("Asia/Tokyo")
ET = ZoneInfo("America/New_York")

# Abort without overwriting latest_movers.md if fewer than this many tickers
# return a valid bar for the target session date.
MIN_COVERAGE = 225

# TSE codes are 4 characters: traditionally 4 digits, now also alphanumeric (e.g. 285A, 543A)
TSE_CODE_RE = re.compile(r"^[0-9][0-9A-Z]{3}$")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("fetch_movers")


def format_tse_ticker(raw_ticker: str) -> Optional[str]:
    """Normalize a raw ticker string to a TSE '.T' symbol, or return None."""
    ticker = raw_ticker.strip().upper().replace('"', "")
    if ticker.endswith(".T"):
        code = ticker[:-2]
    else:
        code = ticker
    if TSE_CODE_RE.match(code):
        return f"{code}.T"
    return None


def load_ewj_holdings(path: Path) -> Dict[str, str]:
    """Parse iShares EWJ_holdings.csv, skipping metadata headers and footer."""
    if not path.exists():
        log.warning("EWJ holdings file not found: %s", path)
        return {}

    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header_idx: Optional[int] = None
    for idx, line in enumerate(lines):
        if line.startswith("Ticker,Name,"):
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError(f"Could not locate CSV header row ('Ticker,Name,...') in {path}")

    data_lines: List[str] = [lines[header_idx]]
    for line in lines[header_idx + 1 :]:
        if not line.strip():
            # Blank line marks the start of the BlackRock legal disclaimer footer.
            break
        data_lines.append(line)

    holdings: Dict[str, str] = {}
    reader = csv.DictReader(io.StringIO("\n".join(data_lines)))
    for row in reader:
        asset_class = (row.get("Asset Class") or "").strip()
        location = (row.get("Location") or "").strip()
        exchange = (row.get("Exchange") or "").strip()
        market_currency = (row.get("Market Currency") or "").strip()

        if asset_class != "Equity":
            continue
        if location != "Japan" and "Tokyo" not in exchange and market_currency != "JPY":
            continue

        ticker = format_tse_ticker(row.get("Ticker") or "")
        if not ticker:
            continue

        name = re.sub(r"\s+", " ", (row.get("Name") or "").strip())
        holdings[ticker] = name

    log.info("Loaded %d Japanese equity tickers from %s", len(holdings), path.name)
    return holdings


def load_nikkei225(path: Path) -> Dict[str, str]:
    """Load Nikkei 225 constituents from nikkei225.csv."""
    if not path.exists():
        log.warning("Nikkei 225 file not found: %s", path)
        return {}

    constituents: Dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_ticker = row.get("Ticker") or row.get("Code") or ""
            ticker = format_tse_ticker(raw_ticker)
            if not ticker:
                continue
            name = re.sub(r"\s+", " ", (row.get("Name") or "").strip())
            constituents[ticker] = name

    log.info("Loaded %d tickers from %s", len(constituents), path.name)
    return constituents


def build_universe(
    ewj: Dict[str, str], nikkei: Dict[str, str], output_path: Path
) -> Dict[str, str]:
    """Merge EWJ and Nikkei 225 holdings, deduplicate, and write universe.csv."""
    all_tickers = sorted(set(ewj) | set(nikkei))
    universe: Dict[str, str] = {}

    rows: List[Tuple[str, str, str]] = []
    for ticker in all_tickers:
        sources: List[str] = []
        if ticker in ewj:
            sources.append("EWJ")
        if ticker in nikkei:
            sources.append("Nikkei225")
        # Prefer Nikkei 225 display name (mixed case) when available, else EWJ name.
        name = nikkei.get(ticker) or ewj.get(ticker) or ticker
        universe[ticker] = name
        rows.append((ticker, name, "+".join(sources)))

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Ticker", "Name", "Sources"])
        writer.writerows(rows)

    log.info("Wrote %d deduplicated tickers to %s", len(universe), output_path.name)
    return universe


def extract_ticker_df(
    data: pd.DataFrame, ticker: str, single: bool
) -> Optional[pd.DataFrame]:
    """Extract the OHLCV DataFrame for one ticker from yf.download output."""
    try:
        if single:
            return data if "Close" in data.columns else None
        if ticker not in data.columns.get_level_values(0):
            return None
        ticker_df = data[ticker]
        if not isinstance(ticker_df, pd.DataFrame) or "Close" not in ticker_df.columns:
            return None
        return ticker_df
    except (KeyError, TypeError):
        return None


def extract_close_series(
    ticker_df: Optional[pd.DataFrame],
) -> Optional[pd.Series]:
    """Extract a clean non-NaN Close series from a ticker OHLCV DataFrame."""
    if ticker_df is None or "Close" not in ticker_df.columns:
        return None
    series = ticker_df["Close"]
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    series = pd.to_numeric(series, errors="coerce").dropna()
    if series.empty:
        return None
    return series.sort_index()


def has_unfinalized_bar(ticker_df: Optional[pd.DataFrame]) -> Optional[date]:
    """Return the date of the latest 1d row if Close is NaN but Open or Volume is populated."""
    if ticker_df is None or ticker_df.empty or "Close" not in ticker_df.columns:
        return None

    sorted_df = ticker_df.sort_index()
    last_row = sorted_df.iloc[-1]
    close_val = last_row.get("Close")
    if isinstance(close_val, pd.Series):
        close_val = close_val.iloc[0]
    if pd.notna(close_val):
        return None

    open_val = last_row.get("Open")
    if isinstance(open_val, pd.Series):
        open_val = open_val.iloc[0]
    vol_val = last_row.get("Volume")
    if isinstance(vol_val, pd.Series):
        vol_val = vol_val.iloc[0]

    has_open = pd.notna(open_val)
    has_volume = pd.notna(vol_val) and float(vol_val) > 0
    if not (has_open or has_volume):
        return None

    return pd.Timestamp(sorted_df.index[-1]).date()


def fetch_intraday_fallback_closes(
    candidates: Dict[str, date],
) -> Dict[str, float]:
    """Batch-fetch last non-NaN 5m close for tickers whose 1d Close is still NaN."""
    if not candidates:
        return {}

    tickers = sorted(candidates.keys())
    log.info(
        "Fetching 5m intraday fallback closes for %d ticker(s) with unfinalized 1d Close=NaN...",
        len(tickers),
    )

    intraday = yf.download(
        tickers=tickers,
        period="1d",
        interval="5m",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )

    if intraday is None or intraday.empty:
        return {}

    single = len(tickers) == 1 and not isinstance(intraday.columns, pd.MultiIndex)
    filled: Dict[str, float] = {}

    for ticker in tickers:
        expected_date = candidates[ticker]
        ticker_df = extract_ticker_df(intraday, ticker, single=single)
        close = extract_close_series(ticker_df)
        if close is None or close.empty:
            continue

        # Convert bar timestamps to Asia/Tokyo so we match the exact TSE session date.
        idx = close.index
        if getattr(idx, "tz", None) is None:
            idx_jst = idx.tz_localize("UTC").tz_convert(JST)
        else:
            idx_jst = idx.tz_convert(JST)

        same_day = close[idx_jst.date == expected_date]
        if same_day.empty:
            continue

        last_val = float(same_day.iloc[-1])
        if last_val > 0:
            filled[ticker] = last_val

    log.info(
        "Filled %d/%d unfinalized 1d Close=NaN bar(s) from 5m intraday closes.",
        len(filled),
        len(candidates),
    )
    return filled


def fetch_daily_moves(
    universe: Dict[str, str], target_date: Optional[date] = None
) -> Tuple[Optional[date], List[dict], List[str], List[str], Counter, int]:
    """Download 5d daily bars and compute daily % change for target_date or latest session."""
    tickers = list(universe.keys())
    log.info("Downloading 5d daily bars for %d tickers via yfinance...", len(tickers))

    data = yf.download(
        tickers=tickers,
        period="5d",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )

    if data is None or data.empty:
        return None, [], tickers, [], Counter(), 0

    single = len(tickers) == 1 and not isinstance(data.columns, pd.MultiIndex)
    close_by_ticker: Dict[str, pd.Series] = {}
    fallback_candidates: Dict[str, date] = {}
    missing_or_invalid: List[str] = []

    for ticker in tickers:
        ticker_df = extract_ticker_df(data, ticker, single=single)
        close = extract_close_series(ticker_df)
        if close is not None:
            close_by_ticker[ticker] = close

        pending_date = has_unfinalized_bar(ticker_df)
        if pending_date is not None:
            if target_date is None or pending_date == target_date:
                fallback_candidates[ticker] = pending_date

    fallback_closes = fetch_intraday_fallback_closes(fallback_candidates)
    fallback_used = 0
    for ticker, fallback_close in fallback_closes.items():
        pending_date = fallback_candidates[ticker]
        existing = close_by_ticker.get(ticker)
        new_bar = pd.Series(
            [fallback_close], index=pd.DatetimeIndex([pd.Timestamp(pending_date)])
        )
        if existing is None:
            close_by_ticker[ticker] = new_bar
        else:
            # Replace/append for pending_date while keeping earlier daily closes intact.
            filtered = existing[pd.DatetimeIndex(existing.index).date != pending_date]
            close_by_ticker[ticker] = pd.concat([filtered, new_bar]).sort_index()
        fallback_used += 1

    parsed_series: List[Tuple[str, date, pd.Series]] = []
    latest_dates: Counter = Counter()

    for ticker in tickers:
        close = close_by_ticker.get(ticker)
        if close is None or len(close) < 2:
            missing_or_invalid.append(ticker)
            continue

        bar_date = pd.Timestamp(close.index[-1]).date()
        latest_dates[bar_date] += 1
        parsed_series.append((ticker, bar_date, close))

    if not parsed_series:
        return None, [], missing_or_invalid, [], latest_dates, fallback_used

    if target_date is not None:
        session_date = target_date
    else:
        # Use the most common latest bar date across the universe (tie-break by newer date).
        session_date = max(latest_dates.items(), key=lambda item: (item[1], item[0]))[0]

    movers: List[dict] = []
    stale_tickers: List[str] = []

    for ticker, bar_date, close in parsed_series:
        if bar_date != session_date:
            stale_tickers.append(f"{ticker} (latest: {bar_date})")
            continue

        prev_close = float(close.iloc[-2])
        last_close = float(close.iloc[-1])
        if prev_close <= 0:
            missing_or_invalid.append(ticker)
            continue

        pct_change = ((last_close - prev_close) / prev_close) * 100.0
        movers.append(
            {
                "ticker": ticker,
                "name": universe[ticker],
                "close": last_close,
                "prev_close": prev_close,
                "pct_change": pct_change,
            }
        )

    return session_date, movers, missing_or_invalid, stale_tickers, latest_dates, fallback_used


def format_table(rows: List[dict]) -> List[str]:
    """Render a Markdown table for a list of mover dicts."""
    lines = [
        "| Rank | Ticker | Company Name | Close (JPY) | % Change |",
        "| ---: | :--- | :--- | ---: | ---: |",
    ]
    for idx, row in enumerate(rows, start=1):
        name = row["name"].replace("|", "\\|")
        lines.append(
            f"| {idx} | `{row['ticker']}` | {name} | "
            f"{row['close']:,.2f} | {row['pct_change']:+.2f}% |"
        )
    return lines


def write_markdown_report(
    output_path: Path,
    session_date,
    now_jst: datetime,
    now_et: datetime,
    movers: List[dict],
    total_universe: int,
    stale_count: int,
    missing_count: int,
    fallback_count: int = 0,
) -> None:
    """Write Top 15 Gainers and Top 15 Losers to latest_movers.md."""
    gainers = sorted(movers, key=lambda x: x["pct_change"], reverse=True)[:15]
    losers = sorted(movers, key=lambda x: x["pct_change"])[:15]

    lines = [
        "# TSE Major Movers",
        "",
        f"**Session Date (TSE):** {session_date.isoformat()}",
        "",
        f"- **Generated (JST):** {now_jst.strftime('%Y-%m-%d %H:%M %Z')}",
        f"- **Generated (ET):** {now_et.strftime('%Y-%m-%d %H:%M %Z')}",
        f"- **Universe:** {total_universe} unique TSE tickers (EWJ + Nikkei 225)",
        f"- **Included:** {len(movers)} | **Stale:** {stale_count} | **Missing/Delisted:** {missing_count}",
    ]
    if fallback_count:
        lines.append(
            f"- **5m Intraday Fallback:** {fallback_count} ticker(s) filled from final 5m bar (`1d` Close was `NaN`)"
        )
    lines.extend([
        "",
        "## Top 15 Gainers",
        "",
        *format_table(gainers),
        "",
        "## Top 15 Losers",
        "",
        *format_table(losers),
        "",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote report to %s", output_path.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch daily Top 15 TSE gainers and losers across EWJ + Nikkei 225."
    )
    parser.add_argument(
        "--require-today",
        action="store_true",
        help=(
            "Skip gracefully on Tokyo weekends/holidays or when Yahoo Finance has not "
            "finalized today's Asia/Tokyo close yet."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    ewj = load_ewj_holdings(EWJ_CSV)
    nikkei = load_nikkei225(NIKKEI_CSV)
    universe = build_universe(ewj, nikkei, UNIVERSE_CSV)

    if not universe:
        log.error("Universe is empty; nothing to fetch.")
        return 1

    now_jst = datetime.now(JST)
    now_et = now_jst.astimezone(ET)
    today_jst = now_jst.date()

    # In --require-today mode, skip gracefully on Tokyo weekends.
    if args.require_today and today_jst.weekday() >= 5:
        log.info(
            "Today (%s JST) is a weekend in Tokyo; skipping market download (--require-today).",
            today_jst.isoformat(),
        )
        return 0

    target_date = today_jst if args.require_today else None
    (
        session_date,
        movers,
        missing_or_invalid,
        stale_tickers,
        latest_dates,
        fallback_used,
    ) = fetch_daily_moves(universe, target_date=target_date)

    if missing_or_invalid:
        sample = ", ".join(missing_or_invalid[:10])
        suffix = "..." if len(missing_or_invalid) > 10 else ""
        log.warning(
            "Skipped %d missing/delisted/insufficient-data tickers: %s%s",
            len(missing_or_invalid),
            sample,
            suffix,
        )

    if not movers or session_date is None:
        most_common = latest_dates.most_common(1)[0][0] if latest_dates else None
        if args.require_today:
            log.info(
                "No completed bars found for %s (latest available bar date: %s). "
                "TSE may be closed for a holiday or Yahoo Finance has not finalized "
                "today's close yet. Leaving %s unchanged.",
                today_jst.isoformat(),
                most_common,
                OUTPUT_MD.name,
            )
            return 0
        log.warning(
            "No usable price data returned by yfinance. Leaving %s unchanged.",
            OUTPUT_MD.name,
        )
        return 0

    if not args.require_today and session_date != today_jst:
        log.info(
            "Using most recent completed TSE session returned by yfinance: %s (today JST: %s).",
            session_date.isoformat(),
            today_jst.isoformat(),
        )

    if stale_tickers:
        sample = ", ".join(stale_tickers[:10])
        suffix = "..." if len(stale_tickers) > 10 else ""
        log.warning(
            "%d ticker(s) did not match session %s on Yahoo Finance and were excluded: %s%s",
            len(stale_tickers),
            session_date.isoformat(),
            sample,
            suffix,
        )

    if len(movers) < MIN_COVERAGE:
        log.error(
            "Insufficient coverage for session %s: only %d/%d tickers returned a valid bar "
            "(minimum required: %d). Aborting without overwriting %s.",
            session_date.isoformat(),
            len(movers),
            len(universe),
            MIN_COVERAGE,
            OUTPUT_MD.name,
        )
        return 1

    write_markdown_report(
        output_path=OUTPUT_MD,
        session_date=session_date,
        now_jst=now_jst,
        now_et=now_et,
        movers=movers,
        total_universe=len(universe),
        stale_count=len(stale_tickers),
        missing_count=len(missing_or_invalid),
        fallback_count=fallback_used,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
