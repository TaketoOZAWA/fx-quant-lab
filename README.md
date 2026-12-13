# fx-quant-lab

Python 3.11+ ベースの個人向けFXクオンツ開発・検証・運用プラットフォーム。

## アーキテクチャ

```text
fx-quant-lab/
├── config/                  # YAML設定ファイル（通貨ペア・タイムフレーム等）
├── data/                    # ローカル時系列データ（Parquet / DuckDB, Git管理外）
├── logs/                    # 構造化ログ出力先（Git管理外）
├── src/fx_quant_lab/
│   ├── config.py            # YAML + .env 統合設定ローダー
│   ├── logging.py           # structlog 構造化ログ設定（UTC）
│   ├── models/              # 共通ドメインモデル（Tick, OHLCBar 等）
│   ├── connectors/          # Connector Layer（業者別 WebSocket / REST アダプター）
│   ├── storage/             # Storage Layer（Parquet / DuckDB 永続化・リサンプリング）
│   ├── research/            # Research Layer（特徴量・BaseStrategy・バックテスト）
│   ├── execution/           # Execution Layer（ペーパートレード・リスク管理・発注）
│   └── monitoring/          # Monitoring Layer（通知・ヘルスチェック）
└── tests/                   # pytest テストスイート
```

## セットアップ

```bash
# 依存関係のインストール（開発ツール込み）
uv sync --dev

# 環境変数テンプレートをコピー（機密情報は .env に記入し Git 管理外とする）
cp .env.example .env
```

## CLI（Phase 1: データ収集・バックフィル・確認）

```bash
# リアルタイム WebSocket 収集（Ctrl+C で安全にバッファフラッシュして終了）
uv run --no-sync fx-quant-lab collect

# 時間指定でのテスト収集（例: 60秒）
uv run --no-sync fx-quant-lab collect --duration-sec 60

# GMOコイン REST API からの過去データ補完（UTC指定）
uv run --no-sync fx-quant-lab backfill --symbol USD_JPY --timeframe 1m --start 2026-05-11T00:00:00Z --end 2026-05-11T23:59:59Z

# CSV からのヒストリカルデータインポート
uv run --no-sync fx-quant-lab import-csv --path historical.csv --symbol USD_JPY --timeframe 1m

# 蓄積バーのサマリー確認（表示時のみ JST 変換）
uv run --no-sync fx-quant-lab inspect --symbol USD_JPY --timeframe 1m

# Phase 2: バックテスト実行（スプレッド・スリッページ考慮）
uv run --no-sync fx-quant-lab backtest --symbol USD_JPY --timeframe 1m --strategy ma_cross

# Phase 2: ウォークフォワード検証（WFA）
uv run --no-sync fx-quant-lab walk-forward --symbol USD_JPY --timeframe 1m --train-bars 500 --test-bars 200

# Phase 3: ペーパートレード実行（デフォルトは安全な paper モード）
uv run --no-sync fx-quant-lab trade --mode paper --strategy ma_cross --timeframe 1m

# Phase 3: 実口座運用（.env に API キー設定後、明示的に --confirm-live が必要）
uv run --no-sync fx-quant-lab trade --mode live --strategy ma_cross --timeframe 1m --confirm-live
```

## 品質チェック・テスト

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest
```
