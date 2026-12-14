"""Command-line interface for fx-quant-lab Phase 1 ingestion and data management."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from fx_quant_lab.backfill import backfill_symbol_bars
from fx_quant_lab.config import EnvSecrets, Settings, load_settings
from fx_quant_lab.connectors.gmo_fx import GmoFxConnector
from fx_quant_lab.execution import (
    BaseExecutor,
    GmoFxLiveExecutor,
    PaperExecutor,
    PositionSizer,
    RiskManager,
    TradingRunner,
)
from fx_quant_lab.ingestion import MarketDataCollector
from fx_quant_lab.logging import configure_logging, get_logger
from fx_quant_lab.monitoring import (
    BaseNotifier,
    CompositeNotifier,
    DiscordWebhookNotifier,
    LogOnlyNotifier,
    SlackWebhookNotifier,
)
from fx_quant_lab.research import (
    BacktestConfig,
    BacktestEngine,
    BaseStrategy,
    LightGBMStrategy,
    MeanReversionZScoreStrategy,
    MLStrategyConfig,
    MovingAverageCrossStrategy,
    VolatilityBreakoutStrategy,
    WalkForwardAnalyzer,
    analyze_paper_fills,
    analyze_trades,
    infer_pip_size,
    optimize_lgbm_strategy,
    train_test_split_bars,
)
from fx_quant_lab.storage.parquet_store import ParquetMarketDataStore
from fx_quant_lab.storage.resampler import resample_bars


def _parse_utc_datetime(raw: str) -> datetime:
    """Parse ISO date or datetime string into a UTC-aware datetime."""
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _build_store(settings: Settings) -> ParquetMarketDataStore:
    return ParquetMarketDataStore(
        ticks_dir=settings.storage.ticks_dir,
        bars_dir=settings.storage.bars_dir,
        duckdb_path=settings.storage.duckdb_path,
    )


async def _cmd_collect(settings: Settings, duration_sec: float | None) -> None:
    connector = GmoFxConnector(
        ws_config=settings.market_data.websocket,
        validation_config=settings.market_data.validation,
    )
    store = _build_store(settings)
    collector = MarketDataCollector(
        connector,
        store,
        symbols=settings.market_data.symbols,
        timeframes=settings.market_data.timeframes,
    )
    await collector.run(duration_sec=duration_sec)


async def _cmd_backfill(
    settings: Settings,
    *,
    symbol: str | None,
    all_symbols: bool,
    timeframe: str,
    start_raw: str | None,
    end_raw: str | None,
    days: int | None,
    chunk_days: int,
    skip_existing: bool,
) -> None:
    if days is not None:
        end_utc = datetime.now(UTC)
        start_utc = end_utc - timedelta(days=days)
    elif start_raw is not None and end_raw is not None:
        start_utc = _parse_utc_datetime(start_raw)
        end_utc = _parse_utc_datetime(end_raw)
    else:
        raise ValueError("Specify either --days N or both --start and --end.")

    if all_symbols:
        target_symbols = list(settings.market_data.symbols)
    elif symbol is not None:
        target_symbols = [symbol]
    else:
        raise ValueError("Specify either --symbol SYMBOL or --all-symbols.")

    connector = GmoFxConnector(
        ws_config=settings.market_data.websocket,
        validation_config=settings.market_data.validation,
    )
    store = _build_store(settings)
    try:
        for sym in target_symbols:
            await backfill_symbol_bars(
                connector,
                store,
                symbol=sym,
                timeframe=timeframe,
                start_utc=start_utc,
                end_utc=end_utc,
                chunk_days=chunk_days,
                skip_existing=skip_existing,
            )
    finally:
        await connector.close()


def _cmd_import_csv(
    settings: Settings,
    *,
    csv_path: Path,
    symbol: str,
    timeframe: str,
) -> None:
    logger = get_logger(__name__)
    store = _build_store(settings)
    written = store.import_bars_from_csv(csv_path, symbol=symbol, timeframe=timeframe)
    logger.info(
        "csv_import_completed",
        csv_path=str(csv_path),
        symbol=symbol,
        timeframe=timeframe,
        bars_written=written,
    )


def _cmd_inspect(settings: Settings, *, symbol: str, timeframe: str) -> None:
    store = _build_store(settings)
    display_tz = ZoneInfo(settings.app.timezone_display)
    df = store.read_bars(
        symbol=symbol,
        timeframe=timeframe,
        start_utc=datetime(2000, 1, 1, tzinfo=UTC),
        end_utc=datetime(2100, 1, 1, tzinfo=UTC),
    )
    if df.is_empty():
        print(f"No bars found for symbol={symbol}, timeframe={timeframe}.")
        return

    first_ts = df["timestamp"][0].astimezone(display_tz)
    last_ts = df["timestamp"][-1].astimezone(display_tz)
    last_close = df["close"][-1]
    print(
        f"symbol={symbol} timeframe={timeframe} count={df.height} "
        f"range=[{first_ts.isoformat()} .. {last_ts.isoformat()}] last_close={last_close:.5f}"
    )


def _create_strategy(name: str, *, model_path: Path | None = None) -> BaseStrategy:
    if name == "ma_cross":
        return MovingAverageCrossStrategy()
    if name == "mean_reversion":
        return MeanReversionZScoreStrategy()
    if name == "vol_breakout":
        return VolatilityBreakoutStrategy()
    if name == "lgbm":
        if model_path is None:
            raise ValueError("--model-path is required when --strategy lgbm.")
        return LightGBMStrategy.load(model_path)
    raise ValueError(
        f"Unknown strategy '{name}'. Choose: ma_cross, mean_reversion, vol_breakout, lgbm"
    )


def _cmd_backtest(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    strategy_name: str,
    start_raw: str,
    end_raw: str,
    output_dir: Path | None,
) -> None:
    store = _build_store(settings)
    bars = store.read_bars(
        symbol=symbol,
        timeframe=timeframe,
        start_utc=_parse_utc_datetime(start_raw),
        end_utc=_parse_utc_datetime(end_raw),
    )
    if bars.is_empty():
        print(f"No bars found for symbol={symbol}, timeframe={timeframe} in requested range.")
        return

    strategy = _create_strategy(strategy_name)
    cfg = BacktestConfig(pip_size=infer_pip_size(symbol))
    result = BacktestEngine(cfg).run(strategy, bars)
    print(result.metrics.format_report(f"{symbol} {timeframe} | {result.strategy_name}"))
    if output_dir is not None:
        result.save_report(output_dir)
        print(f"Saved report artifacts to: {output_dir}")


def _cmd_walk_forward(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    start_raw: str,
    end_raw: str,
    train_bars: int,
    test_bars: int,
) -> None:
    store = _build_store(settings)
    bars = store.read_bars(
        symbol=symbol,
        timeframe=timeframe,
        start_utc=_parse_utc_datetime(start_raw),
        end_utc=_parse_utc_datetime(end_raw),
    )
    if bars.is_empty():
        print(f"No bars found for symbol={symbol}, timeframe={timeframe} in requested range.")
        return

    param_grid = [
        {"fast": 10, "slow": 30},
        {"fast": 20, "slow": 50},
        {"fast": 30, "slow": 90},
    ]
    cfg = BacktestConfig(pip_size=infer_pip_size(symbol))
    wfa = WalkForwardAnalyzer(cfg).run(
        bars,
        lambda p: MovingAverageCrossStrategy(
            fast_window=int(p["fast"]), slow_window=int(p["slow"])
        ),
        param_grid,
        train_bars=train_bars,
        test_bars=test_bars,
    )
    print(wfa.oos_metrics.format_report(f"WFA OOS ({len(wfa.folds)} folds) | {symbol} {timeframe}"))


def _cmd_train_ml(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    start_raw: str,
    end_raw: str,
    horizon_bars: int,
    buy_threshold: float,
    sell_threshold: float,
    train_ratio: float,
    output_model: Path,
) -> None:
    store = _build_store(settings)
    start_utc = _parse_utc_datetime(start_raw)
    end_utc = _parse_utc_datetime(end_raw)
    bars = store.read_bars(symbol=symbol, timeframe=timeframe, start_utc=start_utc, end_utc=end_utc)
    if timeframe != "1m":
        bars_1m = store.read_bars(
            symbol=symbol, timeframe="1m", start_utc=start_utc, end_utc=end_utc
        )
        if not bars_1m.is_empty():
            rolled = resample_bars(bars_1m, timeframe)
            if rolled.height > bars.height:
                bars = rolled

    if bars.is_empty():
        print(f"No bars found for symbol={symbol}, timeframe={timeframe} in requested range.")
        return

    train_df, test_df = train_test_split_bars(bars, train_ratio=train_ratio)
    ml_cfg = MLStrategyConfig(
        horizon_bars=horizon_bars,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
    )
    strategy = LightGBMStrategy(ml_cfg)
    report = strategy.fit(train_df)
    strategy.save(output_model)

    print(
        f"=== LightGBM Training Summary ({symbol} {timeframe}) ===\n"
        f"Train Samples : {report.samples_used:,}\n"
        f"Positive Ratio: {report.positive_ratio:.2%}\n"
        f"Train AUC     : {report.train_auc:.4f}\n"
        f"Val AUC       : {report.val_auc:.4f}\n"
        f"Saved Model   : {output_model}"
    )
    print("Top Features:")
    for feat, imp in report.top_features:
        print(f"  - {feat:<18s}: {imp:.2%}")

    bt_cfg = BacktestConfig(pip_size=infer_pip_size(symbol))
    oos_res = BacktestEngine(bt_cfg).run(strategy, test_df)
    print()
    print(oos_res.metrics.format_report(f"OOS Backtest ({symbol} {timeframe} | {strategy.name})"))


def _cmd_optimize_ml(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    start_raw: str,
    end_raw: str,
    n_trials: int,
    min_trades: int,
    train_ratio: float,
    output_model: Path,
) -> None:
    store = _build_store(settings)
    start_utc = _parse_utc_datetime(start_raw)
    end_utc = _parse_utc_datetime(end_raw)
    bars = store.read_bars(symbol=symbol, timeframe=timeframe, start_utc=start_utc, end_utc=end_utc)
    if timeframe != "1m":
        bars_1m = store.read_bars(
            symbol=symbol, timeframe="1m", start_utc=start_utc, end_utc=end_utc
        )
        if not bars_1m.is_empty():
            rolled = resample_bars(bars_1m, timeframe)
            if rolled.height > bars.height:
                bars = rolled

    if bars.is_empty():
        print(f"No bars found for symbol={symbol}, timeframe={timeframe} in requested range.")
        return

    bt_cfg = BacktestConfig(pip_size=infer_pip_size(symbol))
    res = optimize_lgbm_strategy(
        bars,
        backtest_config=bt_cfg,
        train_ratio=train_ratio,
        n_trials=n_trials,
        min_trades=min_trades,
    )
    res.best_strategy.save(output_model)
    cfg = res.best_config
    bt_best = res.best_backtest_config
    sess_str = ",".join(cfg.allowed_sessions) if cfg.allowed_sessions else "ALL"
    sl_str = f"{bt_best.stop_loss_atr_mult:.1f}xATR" if bt_best.stop_loss_atr_mult else "None"
    tp_str = f"{bt_best.take_profit_atr_mult:.1f}xATR" if bt_best.take_profit_atr_mult else "None"
    print(
        f"=== Optuna LightGBM Optimization ({symbol} {timeframe}, "
        f"{res.trials_completed} trials) ===\n"
        f"Best Inner Val Sharpe : {res.best_inner_val_score:.3f}\n"
        f"Best Horizon (bars)   : {cfg.horizon_bars}\n"
        f"Best Thresholds       : buy>={cfg.buy_threshold:.2f}, sell<={cfg.sell_threshold:.2f}\n"
        f"Regime Filters        : min_atr_pct={cfg.min_atr_pct:.5f}, sessions={sess_str}\n"
        f"Risk Barriers (SL/TP) : SL={sl_str}, TP={tp_str}\n"
        f"Best Params           : leaves={cfg.num_leaves}, min_child={cfg.min_child_samples}, "
        f"lr={cfg.learning_rate:.4f}, n_est={cfg.n_estimators}\n"
        f"Final Train/Val AUC   : {res.final_train_report.train_auc:.4f} / "
        f"{res.final_train_report.val_auc:.4f}\n"
        f"Saved Model           : {output_model}"
    )
    print()
    print(res.oos_metrics.format_report(f"Untouched OOS Backtest ({symbol} {timeframe})"))


def _cmd_analyze_trades(
    settings: Settings,
    *,
    symbol: str | None,
    timeframe: str,
    strategy_name: str,
    model_path: Path | None,
    start_raw: str,
    end_raw: str,
    oos_only: bool,
    train_ratio: float,
    sl_atr: float | None,
    tp_atr: float | None,
    paper_fills_path: Path | None,
    output_dir: Path | None,
) -> None:
    if paper_fills_path is not None:
        summary_df = analyze_paper_fills(paper_fills_path)
        if summary_df.is_empty():
            print(f"No closed paper trades found in {paper_fills_path}.")
            return
        print(f"=== Paper Trading Post-Trade Summary ({paper_fills_path}) ===")
        print(summary_df)
        return

    if symbol is None:
        raise ValueError("Specify --symbol (or --paper-fills for paper fill log analysis).")

    store = _build_store(settings)
    start_utc = _parse_utc_datetime(start_raw)
    end_utc = _parse_utc_datetime(end_raw)
    bars = store.read_bars(symbol=symbol, timeframe=timeframe, start_utc=start_utc, end_utc=end_utc)
    if timeframe != "1m":
        bars_1m = store.read_bars(
            symbol=symbol, timeframe="1m", start_utc=start_utc, end_utc=end_utc
        )
        if not bars_1m.is_empty():
            rolled = resample_bars(bars_1m, timeframe)
            if rolled.height > bars.height:
                bars = rolled

    if bars.is_empty():
        print(f"No bars found for symbol={symbol}, timeframe={timeframe} in requested range.")
        return

    eval_bars = train_test_split_bars(bars, train_ratio=train_ratio)[1] if oos_only else bars
    strategy = _create_strategy(strategy_name, model_path=model_path)
    pip = infer_pip_size(symbol)
    bt_cfg = BacktestConfig(
        pip_size=pip,
        stop_loss_atr_mult=sl_atr,
        take_profit_atr_mult=tp_atr,
    )
    bt_res = BacktestEngine(bt_cfg).run(strategy, eval_bars)
    report = analyze_trades(bt_res, eval_bars, pip_size=pip)
    print(report.format_report(f"{symbol} {timeframe} | {strategy.name}"))
    if output_dir is not None:
        report.save_report(output_dir)
        print(f"Saved post-trade analytics artifacts to: {output_dir}")


def _build_notifier(env: EnvSecrets) -> BaseNotifier:
    channels: list[BaseNotifier] = [LogOnlyNotifier()]
    if env.discord_webhook_url.get_secret_value().strip():
        channels.append(DiscordWebhookNotifier(env.discord_webhook_url))
    if env.slack_webhook_url.get_secret_value().strip():
        channels.append(SlackWebhookNotifier(env.slack_webhook_url))
    return CompositeNotifier(channels)


async def _cmd_trade(
    settings: Settings,
    env: EnvSecrets,
    *,
    mode: str,
    strategy_name: str,
    model_path: Path | None,
    timeframe: str,
    duration_sec: float | None,
    confirm_live: bool,
) -> None:
    connector = GmoFxConnector(
        ws_config=settings.market_data.websocket,
        validation_config=settings.market_data.validation,
    )
    strategy = _create_strategy(strategy_name, model_path=model_path)
    risk_manager = RiskManager(
        settings.execution.initial_capital,
        settings.risk,
        state_path=settings.execution.risk_state_path,
    )
    sizer = PositionSizer(settings.risk)
    notifier = _build_notifier(env)

    executor: BaseExecutor
    if mode == "live":
        executor = GmoFxLiveExecutor(
            api_key=env.gmo_fx_api_key,
            api_secret=env.gmo_fx_api_secret,
            enable_live_trading=confirm_live,
        )
    else:
        executor = PaperExecutor(
            initial_capital=settings.execution.initial_capital,
            slippage_pips=settings.execution.slippage_pips,
            fills_log_path=settings.execution.paper_fills_path,
            state_path=settings.execution.paper_state_path,
        )

    runner = TradingRunner(
        connector=connector,
        strategy=strategy,
        executor=executor,
        risk_manager=risk_manager,
        sizer=sizer,
        symbols=settings.market_data.symbols,
        timeframe=timeframe,
        risk_config=settings.risk,
        notifier=notifier,
    )
    if settings.execution.warmup_bars > 0:
        await runner.preload_bars(lookback_bars=settings.execution.warmup_bars)
    await runner.run(duration_sec=duration_sec)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fx-quant-lab", description="FX Quant Lab CLI")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_collect = sub.add_parser("collect", help="Start real-time WebSocket tick collection")
    p_collect.add_argument(
        "--duration-sec",
        type=float,
        default=None,
        help="Optional duration in seconds (default: run indefinitely)",
    )

    p_backfill = sub.add_parser("backfill", help="Backfill historical bars via REST API")
    p_backfill.add_argument("--symbol", default=None, help="Symbol (e.g. USD_JPY)")
    p_backfill.add_argument(
        "--all-symbols",
        action="store_true",
        help="Backfill all symbols defined in config/settings.yaml",
    )
    p_backfill.add_argument("--timeframe", default="1m", help="Timeframe (e.g. 1m, 5m, 1h)")
    p_backfill.add_argument("--start", default=None, help="Start UTC ISO timestamp or date")
    p_backfill.add_argument("--end", default=None, help="End UTC ISO timestamp or date")
    p_backfill.add_argument("--days", type=int, default=None, help="Backfill trailing N days")
    p_backfill.add_argument("--chunk-days", type=int, default=7, help="Days per persisted chunk")
    p_backfill.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-fetch even if daily Parquet partitions already exist",
    )

    p_import = sub.add_parser("import-csv", help="Import historical OHLC bars from CSV")
    p_import.add_argument("--path", type=Path, required=True, help="Path to CSV file")
    p_import.add_argument("--symbol", required=True, help="Symbol (e.g. USD_JPY)")
    p_import.add_argument("--timeframe", default="1m", help="Timeframe (e.g. 1m, 5m, 1h)")

    p_inspect = sub.add_parser("inspect", help="Inspect stored bar summary (displayed in JST)")
    p_inspect.add_argument("--symbol", required=True, help="Symbol (e.g. USD_JPY)")
    p_inspect.add_argument("--timeframe", default="1m", help="Timeframe (e.g. 1m, 5m, 1h)")

    p_bt = sub.add_parser("backtest", help="Run vectorized backtest on stored bars (Phase 2)")
    p_bt.add_argument("--symbol", required=True, help="Symbol (e.g. USD_JPY)")
    p_bt.add_argument("--timeframe", default="1m", help="Timeframe (e.g. 1m, 5m, 1h)")
    p_bt.add_argument(
        "--strategy",
        default="ma_cross",
        choices=["ma_cross", "mean_reversion", "vol_breakout"],
    )
    p_bt.add_argument("--start", default="2000-01-01T00:00:00Z", help="Start UTC ISO timestamp")
    p_bt.add_argument("--end", default="2100-01-01T00:00:00Z", help="End UTC ISO timestamp")
    p_bt.add_argument("--output-dir", type=Path, default=None, help="Save report JSON & Parquet")

    p_wfa = sub.add_parser("walk-forward", help="Run Walk-Forward Analysis on stored bars")
    p_wfa.add_argument("--symbol", required=True, help="Symbol (e.g. USD_JPY)")
    p_wfa.add_argument("--timeframe", default="1m", help="Timeframe (e.g. 1m, 5m, 1h)")
    p_wfa.add_argument("--start", default="2000-01-01T00:00:00Z", help="Start UTC ISO timestamp")
    p_wfa.add_argument("--end", default="2100-01-01T00:00:00Z", help="End UTC ISO timestamp")
    p_wfa.add_argument("--train-bars", type=int, default=500, help="In-sample window size (bars)")
    p_wfa.add_argument("--test-bars", type=int, default=200, help="Out-of-sample window size")

    p_trade = sub.add_parser("trade", help="Run real-time paper or live trading engine (Phase 3)")
    p_trade.add_argument("--mode", default="paper", choices=["paper", "live"])
    p_trade.add_argument(
        "--strategy",
        default="ma_cross",
        choices=["ma_cross", "mean_reversion", "vol_breakout", "lgbm"],
    )
    p_trade.add_argument("--model-path", type=Path, default=None, help="Path to saved LGBM model")
    p_trade.add_argument("--timeframe", default="1m", help="Bar timeframe for strategy evaluation")
    p_trade.add_argument("--duration-sec", type=float, default=None, help="Optional run duration")
    p_trade.add_argument(
        "--confirm-live",
        action="store_true",
        help="Explicit safety unlock required when --mode live",
    )

    p_ml = sub.add_parser("train-ml", help="Train LightGBM strategy and evaluate on OOS bars")
    p_ml.add_argument("--symbol", required=True, help="Symbol (e.g. USD_JPY)")
    p_ml.add_argument("--timeframe", default="15m", help="Timeframe (auto-rolled up from 1m)")
    p_ml.add_argument("--start", default="2000-01-01T00:00:00Z", help="Start UTC ISO timestamp")
    p_ml.add_argument("--end", default="2100-01-01T00:00:00Z", help="End UTC ISO timestamp")
    p_ml.add_argument("--horizon", type=int, default=15, help="Forward prediction horizon (bars)")
    p_ml.add_argument("--buy-threshold", type=float, default=0.55)
    p_ml.add_argument("--sell-threshold", type=float, default=0.45)
    p_ml.add_argument("--train-ratio", type=float, default=0.7)
    p_ml.add_argument(
        "--output-model",
        type=Path,
        default=Path("logs/lgbm_model.joblib"),
        help="Destination path for saved LightGBM model artifact",
    )

    p_opt = sub.add_parser(
        "optimize-ml",
        help="Optimize LightGBM hyperparameters & thresholds with Optuna (leak-free IS/OOS)",
    )
    p_opt.add_argument("--symbol", required=True, help="Symbol (e.g. USD_JPY)")
    p_opt.add_argument("--timeframe", default="1h", help="Timeframe (auto-rolled up from 1m)")
    p_opt.add_argument("--start", default="2000-01-01T00:00:00Z", help="Start UTC ISO timestamp")
    p_opt.add_argument("--end", default="2100-01-01T00:00:00Z", help="End UTC ISO timestamp")
    p_opt.add_argument("--trials", type=int, default=20, help="Number of Optuna trials")
    p_opt.add_argument("--min-trades", type=int, default=10, help="Min trades on inner val")
    p_opt.add_argument("--train-ratio", type=float, default=0.7)
    p_opt.add_argument(
        "--output-model",
        type=Path,
        default=Path("logs/lgbm_opt_model.joblib"),
        help="Destination path for optimized LightGBM model artifact",
    )

    p_an = sub.add_parser(
        "analyze-trades",
        help="Post-trade diagnostics: MFE/MAE, session & volatility breakdown, insights",
    )
    p_an.add_argument("--symbol", default=None, help="Symbol (e.g. USD_JPY)")
    p_an.add_argument("--timeframe", default="1h", help="Timeframe (auto-rolled up from 1m)")
    p_an.add_argument(
        "--strategy",
        default="ma_cross",
        choices=["ma_cross", "mean_reversion", "vol_breakout", "lgbm"],
    )
    p_an.add_argument("--model-path", type=Path, default=None, help="Saved LightGBM model path")
    p_an.add_argument("--start", default="2000-01-01T00:00:00Z", help="Start UTC ISO timestamp")
    p_an.add_argument("--end", default="2100-01-01T00:00:00Z", help="End UTC ISO timestamp")
    p_an.add_argument(
        "--oos-only",
        action="store_true",
        help="Analyze only the chronological OOS slice (1 - train_ratio)",
    )
    p_an.add_argument("--train-ratio", type=float, default=0.7)
    p_an.add_argument("--sl-atr", type=float, default=None, help="ATR stop-loss multiplier")
    p_an.add_argument("--tp-atr", type=float, default=None, help="ATR take-profit multiplier")
    p_an.add_argument(
        "--paper-fills",
        type=Path,
        default=None,
        help="Analyze closed trades from a paper_fills.jsonl file instead of backtest",
    )
    p_an.add_argument("--output-dir", type=Path, default=None, help="Save enriched Parquet & JSON")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings, env = load_settings(args.config)
    configure_logging(
        level=settings.logging.level,
        json_output=settings.logging.json_output,
    )

    if args.command == "collect":
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(_cmd_collect(settings, duration_sec=args.duration_sec))
    elif args.command == "backfill":
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(
                _cmd_backfill(
                    settings,
                    symbol=args.symbol,
                    all_symbols=args.all_symbols,
                    timeframe=args.timeframe,
                    start_raw=args.start,
                    end_raw=args.end,
                    days=args.days,
                    chunk_days=args.chunk_days,
                    skip_existing=not args.no_skip_existing,
                )
            )
    elif args.command == "import-csv":
        _cmd_import_csv(
            settings,
            csv_path=args.path,
            symbol=args.symbol,
            timeframe=args.timeframe,
        )
    elif args.command == "inspect":
        _cmd_inspect(settings, symbol=args.symbol, timeframe=args.timeframe)
    elif args.command == "backtest":
        _cmd_backtest(
            settings,
            symbol=args.symbol,
            timeframe=args.timeframe,
            strategy_name=args.strategy,
            start_raw=args.start,
            end_raw=args.end,
            output_dir=args.output_dir,
        )
    elif args.command == "walk-forward":
        _cmd_walk_forward(
            settings,
            symbol=args.symbol,
            timeframe=args.timeframe,
            start_raw=args.start,
            end_raw=args.end,
            train_bars=args.train_bars,
            test_bars=args.test_bars,
        )
    elif args.command == "trade":
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(
                _cmd_trade(
                    settings,
                    env,
                    mode=args.mode,
                    strategy_name=args.strategy,
                    model_path=args.model_path,
                    timeframe=args.timeframe,
                    duration_sec=args.duration_sec,
                    confirm_live=args.confirm_live,
                )
            )
    elif args.command == "train-ml":
        _cmd_train_ml(
            settings,
            symbol=args.symbol,
            timeframe=args.timeframe,
            start_raw=args.start,
            end_raw=args.end,
            horizon_bars=args.horizon,
            buy_threshold=args.buy_threshold,
            sell_threshold=args.sell_threshold,
            train_ratio=args.train_ratio,
            output_model=args.output_model,
        )
    elif args.command == "optimize-ml":
        _cmd_optimize_ml(
            settings,
            symbol=args.symbol,
            timeframe=args.timeframe,
            start_raw=args.start,
            end_raw=args.end,
            n_trials=args.trials,
            min_trades=args.min_trades,
            train_ratio=args.train_ratio,
            output_model=args.output_model,
        )
    elif args.command == "analyze-trades":
        _cmd_analyze_trades(
            settings,
            symbol=args.symbol,
            timeframe=args.timeframe,
            strategy_name=args.strategy,
            model_path=args.model_path,
            start_raw=args.start,
            end_raw=args.end,
            oos_only=args.oos_only,
            train_ratio=args.train_ratio,
            sl_atr=args.sl_atr,
            tp_atr=args.tp_atr,
            paper_fills_path=args.paper_fills,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
