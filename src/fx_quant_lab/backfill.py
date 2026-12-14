"""Chunked, resumable historical bar backfill service with progress logging (FR-04)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from fx_quant_lab.connectors.base import BaseMarketDataConnector
from fx_quant_lab.logging import get_logger
from fx_quant_lab.storage.parquet_store import ParquetMarketDataStore


@dataclass(frozen=True, slots=True)
class BackfillSummary:
    """Summary counters returned after a backfill run."""

    symbol: str
    timeframe: str
    total_chunks: int
    skipped_chunks: int
    failed_chunks: int
    bars_written: int


def _chunk_dates(
    start_utc: datetime, end_utc: datetime, chunk_days: int
) -> list[tuple[date, date]]:
    if chunk_days <= 0:
        raise ValueError("chunk_days must be positive.")
    cur = start_utc.astimezone(UTC).date()
    end_d = end_utc.astimezone(UTC).date()
    chunks: list[tuple[date, date]] = []
    while cur <= end_d:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end_d)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


def _chunk_has_all_weekday_partitions(
    store: ParquetMarketDataStore,
    timeframe: str,
    symbol: str,
    start_d: date,
    end_d: date,
) -> bool:
    """Return True if all Mon-Fri dates in [start_d, end_d] already have Parquet partitions."""
    cur = start_d
    checked_any = False
    while cur <= end_d:
        if cur.weekday() < 5:  # Mon..Fri (FX closed on weekends)
            checked_any = True
            if not store.bar_partition_path(timeframe, symbol, cur).exists():
                return False
        cur += timedelta(days=1)
    return checked_any


async def backfill_symbol_bars(
    connector: BaseMarketDataConnector,
    store: ParquetMarketDataStore,
    *,
    symbol: str,
    timeframe: str,
    start_utc: datetime,
    end_utc: datetime,
    chunk_days: int = 7,
    skip_existing: bool = True,
) -> BackfillSummary:
    """Backfill historical bars in chunks, persisting each chunk immediately for resumability."""
    logger = get_logger(__name__)
    start = start_utc.astimezone(UTC)
    end = end_utc.astimezone(UTC)
    chunks = _chunk_dates(start, end, chunk_days)
    total_chunks = len(chunks)

    skipped = 0
    failed = 0
    total_written = 0

    for idx, (c_start_d, c_end_d) in enumerate(chunks, start=1):
        if skip_existing and _chunk_has_all_weekday_partitions(
            store, timeframe, symbol, c_start_d, c_end_d
        ):
            skipped += 1
            logger.info(
                "backfill_chunk_skipped",
                symbol=symbol,
                timeframe=timeframe,
                progress=f"{idx}/{total_chunks}",
                range=f"{c_start_d.isoformat()}..{c_end_d.isoformat()}",
            )
            continue

        c_start = max(start, datetime(c_start_d.year, c_start_d.month, c_start_d.day, tzinfo=UTC))
        c_end = min(
            end,
            datetime(c_end_d.year, c_end_d.month, c_end_d.day, 23, 59, 59, 999999, tzinfo=UTC),
        )
        try:
            bars = await connector.fetch_historical_bars(symbol, timeframe, c_start, c_end)
            written = store.write_bars(bars)
            total_written += written
            logger.info(
                "backfill_chunk_saved",
                symbol=symbol,
                timeframe=timeframe,
                progress=f"{idx}/{total_chunks}",
                range=f"{c_start_d.isoformat()}..{c_end_d.isoformat()}",
                bars_written=written,
                total_written=total_written,
            )
        except Exception as exc:
            failed += 1
            logger.warning(
                "backfill_chunk_failed",
                symbol=symbol,
                timeframe=timeframe,
                progress=f"{idx}/{total_chunks}",
                range=f"{c_start_d.isoformat()}..{c_end_d.isoformat()}",
                error=str(exc),
            )

    logger.info(
        "backfill_completed",
        symbol=symbol,
        timeframe=timeframe,
        start_utc=start.isoformat(),
        end_utc=end.isoformat(),
        total_chunks=total_chunks,
        skipped_chunks=skipped,
        failed_chunks=failed,
        bars_written=total_written,
    )
    return BackfillSummary(
        symbol=symbol,
        timeframe=timeframe,
        total_chunks=total_chunks,
        skipped_chunks=skipped,
        failed_chunks=failed,
        bars_written=total_written,
    )
