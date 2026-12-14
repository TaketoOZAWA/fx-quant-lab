"""Post-trade analytics: MFE/MAE, session & volatility breakdown, and feedback insights."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from fx_quant_lab.research.backtest import BacktestResult
from fx_quant_lab.research.features import add_atr


def classify_fx_session(ts_utc: datetime) -> str:
    """Classify a UTC timestamp into major FX liquidity sessions."""
    hour = ts_utc.hour
    if 0 <= hour < 7:
        return "Tokyo"
    if 7 <= hour < 13:
        return "London"
    if 13 <= hour < 17:
        return "NY_Overlap"
    if 17 <= hour < 22:
        return "NY"
    return "OffHours"


@dataclass(slots=True)
class PostTradeReport:
    """Structured diagnostic breakdown of closed trades for iterative strategy improvement."""

    total_trades: int
    trades_df: pl.DataFrame
    by_side: pl.DataFrame
    by_session: pl.DataFrame
    by_volatility: pl.DataFrame
    avg_mfe_pips: float
    avg_mae_pips: float
    insights: list[str]

    def format_report(self, title: str = "Post-Trade Analytics") -> str:
        if self.total_trades == 0:
            return f"=== {title} ===\nNo closed trades to analyze."

        lines = [
            f"=== {title} (n={self.total_trades}) ===",
            f"Avg MFE (pips) : {self.avg_mfe_pips:.2f}",
            f"Avg MAE (pips) : {self.avg_mae_pips:.2f}",
            "",
            "[By Side]",
            str(self.by_side),
            "",
            "[By FX Session (UTC Entry)]",
            str(self.by_session),
            "",
            "[By Entry Volatility (ATR Tertile)]",
            str(self.by_volatility),
            "",
            "[Actionable Insights]",
            *[f"  - {item}" for item in self.insights],
        ]
        return "\n".join(lines)

    def save_report(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.trades_df.write_parquet(output_dir / "trades_enriched.parquet")
        summary = {
            "total_trades": self.total_trades,
            "avg_mfe_pips": self.avg_mfe_pips,
            "avg_mae_pips": self.avg_mae_pips,
            "by_side": self.by_side.to_dicts(),
            "by_session": self.by_session.to_dicts(),
            "by_volatility": self.by_volatility.to_dicts(),
            "insights": self.insights,
        }
        (output_dir / "post_trade_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _group_stats(df: pl.DataFrame, group_col: str) -> pl.DataFrame:
    return (
        df.group_by(group_col)
        .agg(
            pl.len().alias("trades"),
            (pl.col("net_pnl") > 0).mean().round(4).alias("win_rate"),
            pl.col("net_pnl").sum().round(2).alias("total_pnl"),
            pl.col("net_pnl").mean().round(2).alias("avg_pnl"),
            pl.col("mfe_pips").mean().round(2).alias("avg_mfe_pips"),
            pl.col("mae_pips").mean().round(2).alias("avg_mae_pips"),
        )
        .sort("total_pnl")
    )


def _build_insights(
    trades_df: pl.DataFrame,
    by_side: pl.DataFrame,
    by_session: pl.DataFrame,
    by_vol: pl.DataFrame,
    avg_mfe_pips: float,
    avg_mae_pips: float,
) -> list[str]:
    insights: list[str] = []

    if not by_session.is_empty():
        worst_s = by_session.row(0, named=True)
        if worst_s["total_pnl"] < 0:
            insights.append(
                f"Worst session: {worst_s['session']} "
                f"(PnL={worst_s['total_pnl']:,.0f}, WR={worst_s['win_rate']:.1%}, "
                f"n={worst_s['trades']}) — consider session filtering."
            )

    if not by_side.is_empty():
        worst_side = by_side.row(0, named=True)
        best_side = by_side.row(-1, named=True)
        if worst_side["side"] != best_side["side"] and worst_side["total_pnl"] < 0:
            insights.append(
                f"Side asymmetry: {worst_side['side']} lost {worst_side['total_pnl']:,.0f} "
                f"vs {best_side['side']} {best_side['total_pnl']:+,.0f}."
            )

    if not by_vol.is_empty():
        worst_v = by_vol.row(0, named=True)
        if worst_v["total_pnl"] < 0:
            insights.append(
                f"Weakest volatility regime: {worst_v['atr_regime']} ATR "
                f"(PnL={worst_v['total_pnl']:,.0f}, avg MAE={worst_v['avg_mae_pips']:.1f} pips)."
            )

    losers = trades_df.filter(pl.col("net_pnl") < 0)
    winners = trades_df.filter(pl.col("net_pnl") > 0)
    if losers.height > 0 and winners.height > 0:
        avg_win_pips = float(winners["net_pips"].mean() or 0.0)  # type: ignore[arg-type]
        avg_loss_pips = abs(float(losers["net_pips"].mean() or 0.0))  # type: ignore[arg-type]
        if avg_loss_pips > avg_win_pips * 1.3:
            insights.append(
                f"Tail-loss risk: avg loss ({avg_loss_pips:.1f} pips) exceeds avg win "
                f"({avg_win_pips:.1f} pips) — add ATR stop-loss (e.g. ~{avg_mae_pips:.0f} pips)."
            )
        if avg_mfe_pips > avg_win_pips * 1.6:
            insights.append(
                f"Profit give-back: avg MFE ({avg_mfe_pips:.1f} pips) >> avg realized win "
                f"({avg_win_pips:.1f} pips) — consider take-profit or trailing stop."
            )

    if not insights:
        insights.append("No major structural weakness detected across side, session, or ATR.")
    return insights


def analyze_trades(
    result: BacktestResult,
    bars: pl.DataFrame,
    *,
    pip_size: float = 0.01,
    atr_window: int = 14,
) -> PostTradeReport:
    """Enrich backtest trades with MFE/MAE, session, and ATR regime for post-trade review."""
    empty_df = pl.DataFrame()
    if not result.trades or bars.is_empty():
        return PostTradeReport(0, empty_df, empty_df, empty_df, empty_df, 0.0, 0.0, [])

    ordered = add_atr(bars.sort("timestamp"), window=atr_window)
    ts_arr = ordered["timestamp"].to_numpy()
    highs = ordered["high"].to_numpy().astype(np.float64)
    lows = ordered["low"].to_numpy().astype(np.float64)
    atrs = ordered[f"atr_{atr_window}"].fill_null(0.0).to_numpy().astype(np.float64)

    # Compute ATR tertiles for regime labeling (low / mid / high)
    positive_atrs = atrs[atrs > 0.0]
    if positive_atrs.size >= 3:
        q33, q66 = (
            float(np.quantile(positive_atrs, 1 / 3)),
            float(np.quantile(positive_atrs, 2 / 3)),
        )
    else:
        q33, q66 = 0.0, float("inf")

    rows: list[dict[str, Any]] = []
    for t in result.trades:
        i0 = int(np.searchsorted(ts_arr, np.datetime64(t.entry_time.replace(tzinfo=None))))
        i1 = int(np.searchsorted(ts_arr, np.datetime64(t.exit_time.replace(tzinfo=None))))
        i0 = min(max(i0, 0), ts_arr.size - 1)
        i1 = min(max(i1, i0 + 1), ts_arr.size)

        seg_high = float(np.max(highs[i0:i1]))
        seg_low = float(np.min(lows[i0:i1]))
        if t.side > 0:
            mfe_price = max(0.0, seg_high - t.entry_price)
            mae_price = max(0.0, t.entry_price - seg_low)
            raw_pips = (t.exit_price - t.entry_price) / pip_size
        else:
            mfe_price = max(0.0, t.entry_price - seg_low)
            mae_price = max(0.0, seg_high - t.entry_price)
            raw_pips = (t.entry_price - t.exit_price) / pip_size

        entry_atr = float(atrs[i0])
        if entry_atr <= q33:
            atr_regime = "low"
        elif entry_atr <= q66:
            atr_regime = "mid"
        else:
            atr_regime = "high"

        rows.append(
            {
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "side": "LONG" if t.side > 0 else "SHORT",
                "session": classify_fx_session(t.entry_time),
                "atr_regime": atr_regime,
                "entry_atr": entry_atr,
                "net_pnl": t.net_pnl,
                "net_pips": raw_pips,
                "cost": t.cost,
                "holding_minutes": t.holding_minutes,
                "mfe_pips": mfe_price / pip_size,
                "mae_pips": mae_price / pip_size,
            }
        )

    trades_df = pl.DataFrame(rows)
    by_side = _group_stats(trades_df, "side")
    by_session = _group_stats(trades_df, "session")
    by_vol = _group_stats(trades_df, "atr_regime")

    avg_mfe = float(np.mean(trades_df["mfe_pips"].to_numpy()))
    avg_mae = float(np.mean(trades_df["mae_pips"].to_numpy()))
    insights = _build_insights(trades_df, by_side, by_session, by_vol, avg_mfe, avg_mae)

    return PostTradeReport(
        total_trades=trades_df.height,
        trades_df=trades_df,
        by_side=by_side,
        by_session=by_session,
        by_volatility=by_vol,
        avg_mfe_pips=avg_mfe,
        avg_mae_pips=avg_mae,
        insights=insights,
    )


def analyze_paper_fills(fills_path: Path) -> pl.DataFrame:
    """Summarize realized PnL and win rate by symbol & session from `paper_fills.jsonl`."""
    if not fills_path.exists():
        return pl.DataFrame()

    closed_rows: list[dict[str, Any]] = []
    for line in fills_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec: dict[str, Any] = json.loads(line)
        if rec.get("action") != "CLOSE":
            continue
        ts = datetime.fromisoformat(str(rec["timestamp_utc"]))
        closed_rows.append(
            {
                "symbol": str(rec["symbol"]),
                "session": classify_fx_session(ts),
                "reason": str(rec.get("reason", "")),
                "realized_pnl": float(rec.get("realized_pnl", 0.0)),
            }
        )

    if not closed_rows:
        return pl.DataFrame()

    df = pl.DataFrame(closed_rows)
    return (
        df.group_by(["symbol", "session"])
        .agg(
            pl.len().alias("closed_trades"),
            (pl.col("realized_pnl") > 0).mean().round(4).alias("win_rate"),
            pl.col("realized_pnl").sum().round(2).alias("total_pnl"),
            pl.col("realized_pnl").mean().round(2).alias("avg_pnl"),
        )
        .sort("total_pnl")
    )
