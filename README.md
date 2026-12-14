# fx-quant-lab

Python 3.11+（推奨: 64-bit Python 3.12）ベースの個人向け FX クオンツ開発・検証・運用プラットフォーム。

---

## 実行手順（最初から順番に実行）

### 手順 1: 前提ツールの確認

以下がインストールされていることを確認する。

* **Python 3.11 以上（64-bit 必須）** — `polars` / `duckdb` / `pyarrow` の公式バイナリ利用に 64-bit 版が必要
* **uv** — Python パッケージ・仮想環境マネージャ
* **Git**

```powershell
uv --version
git --version
```

---

### 手順 2: リポジトリ取得と仮想環境の構築

```powershell
git clone https://github.com/TaketoOZAWA/fx-quant-lab.git
cd fx-quant-lab

# 依存パッケージと開発ツールをインストール（64-bit Python 3.12 を明示）
uv sync --dev --python cpython-3.12.14-windows-x86_64-none
```

> **補足（Windows 環境）**: 64-bit 版の `uv` を使用している場合は `uv sync --dev` のみでも可。32-bit 版 `uv` ではデフォルトで 32-bit Python が選ばれるため、`--python` の明示指定を推奨する。

---

### 手順 3: 環境変数ファイル（`.env`）の作成

テンプレートをコピーして `.env` を作成する（`.env` は `.gitignore` 済みのため Git にはコミットされない）。

```powershell
Copy-Item .env.example .env
```

必要に応じて `.env` を編集する。

* **ペーパートレードのみ**: 空のままでも動作する。Discord / Slack 通知を受け取りたい場合は `DISCORD_WEBHOOK_URL` または `SLACK_WEBHOOK_URL` を設定する。
* **実口座運用（手順 10）**: GMO コイン外国為替 FX の `GMO_FX_API_KEY` と `GMO_FX_API_SECRET` を設定する。

---

### 手順 4: 運用設定ファイル（`config/settings.yaml`）の確認

`config/settings.yaml` で対象通貨ペア・タイムフレーム・リスク管理パラメータを確認・調整する。

* `market_data.symbols`: 対象通貨ペア（初期値: `USD_JPY`, `EUR_JPY`, `EUR_USD`）
* `market_data.timeframes`: 生成する足種（初期値: `1m`, `5m`, `15m`, `1h`）
* `risk.risk_per_trade_pct`: 1 トレードあたりの許容損失率（初期値: `0.01` = 1%）
* `risk.max_daily_loss_pct`: 1 日あたりの最大損失キルスイッチ閾値（初期値: `0.03` = 3%）
* `risk.max_drawdown_pct`: 最大ドローダウン キルスイッチ閾値（初期値: `0.10` = 10%）
* `execution.initial_capital`: ペーパートレード初期資金（初期値: `1000000.0`）
* `execution.warmup_bars`: 起動時に自動プリロードする過去バー本数（初期値: `200`）

---

### 手順 5: インストールと品質チェックの動作確認

すべての静的チェックとユニットテストが通過することを確認する。

```powershell
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy src tests
uv run --no-sync pytest
```

---

### 手順 6: 過去データの取得（バックフィル）と確認

GMO コイン Public REST API から過去バーを取得してローカル Parquet へ保存する（タイムスタンプは **UTC** で指定）。

```powershell
# 例: USD_JPY の 1分足を直近 1 年分まとめて補完（途中中断しても既存日をスキップして再開可能）
uv run --no-sync fx-quant-lab backfill --symbol USD_JPY --timeframe 1m --days 365

# 期間指定で補完する場合（UTC 指定）
uv run --no-sync fx-quant-lab backfill --symbol USD_JPY --timeframe 1m --start 2025-01-15T00:00:00Z --end 2025-01-16T23:59:59Z

# （任意）手元の CSV からインポートする場合
# uv run --no-sync fx-quant-lab import-csv --path historical.csv --symbol USD_JPY --timeframe 1m

# 蓄積データの件数・期間・最新終値を確認（表示時のみ JST 変換）
uv run --no-sync fx-quant-lab inspect --symbol USD_JPY --timeframe 1m
```

---

### 手順 7: リアルタイムデータの収集（Phase 1）

WebSocket 経由でリアルタイムティックを収集し、日付・通貨ペア別の Parquet と各タイムフレームの OHLC バーを自動蓄積する。週末クローズ・メンテナンス時は自動で待機し、切断時は指数バックオフで再接続する。

```powershell
# まずは 60 秒だけテスト収集して動作確認
uv run --no-sync fx-quant-lab collect --duration-sec 60

# 連続収集（Ctrl+C で残バッファを安全にフラッシュして終了）
uv run --no-sync fx-quant-lab collect
```

---

### 手順 8: バックテストとウォークフォワード検証（Phase 2）

蓄積データを用いて、スプレッド・スリッページ・1 バー遅延執行を考慮したバックテストおよび過学習防止のウォークフォワード検証（WFA）を実行する。

利用可能な組み込み戦略: `ma_cross` / `mean_reversion` / `vol_breakout`

```powershell
# 1. 単一戦略のバックテスト（レポート JSON と資産曲線 Parquet を logs/bt_report へ出力）
uv run --no-sync fx-quant-lab backtest --symbol USD_JPY --timeframe 1m --strategy ma_cross --output-dir logs/bt_report

# 2. ウォークフォワード検証（インサンプル最適化 → アウトオブサンプル連結評価）
uv run --no-sync fx-quant-lab walk-forward --symbol USD_JPY --timeframe 1m --train-bars 500 --test-bars 200

# 3. LightGBM 学習型戦略の学習と OOS バックテスト（要: uv sync --dev --extra research）
uv run --no-sync fx-quant-lab train-ml --symbol USD_JPY --timeframe 15m --start 2025-12-14T00:00:00Z --end 2026-12-14T23:59:59Z --output-model logs/lgbm_usd_jpy_15m.joblib

# 4. Optuna によるハイパーパラメータ・閾値の自動最適化（IS内部のみで探索 → 未知OOSで検証）
uv run --no-sync fx-quant-lab optimize-ml --symbol USD_JPY --timeframe 1h --trials 25 --start 2025-12-14T00:00:00Z --end 2026-12-14T23:59:59Z --output-model logs/lgbm_opt_usd_jpy_1h.joblib

# 5. トレード振り返り分析（MFE/MAE・セッション別・ボラティリティ別・改善提案）
uv run --no-sync fx-quant-lab analyze-trades --symbol USD_JPY --timeframe 1h --strategy lgbm --model-path logs/lgbm_opt_usd_jpy_1h.joblib --oos-only --start 2025-12-14T00:00:00Z --end 2026-12-14T23:59:59Z --output-dir logs/post_trade
```

---

### 手順 9: ペーパートレードの開始と運用確認（Phase 3）

実発注を行わずにリアルタイム相場で仮想売買を実行する。起動時に過去バーを自動プリロード（ウォームアップ）し、仮想ポジション・残高・リスク状態を自動永続化するため、プロセス再起動後も状態を復元して継続できる。

```powershell
# ペーパートレード開始（Ctrl+C で安全停止）
uv run --no-sync fx-quant-lab trade --mode paper --strategy mean_reversion --timeframe 1m

# 学習済み LightGBM モデルでペーパートレードする場合
uv run --no-sync fx-quant-lab trade --mode paper --strategy lgbm --model-path logs/lgbm_usd_jpy_15m.joblib --timeframe 15m
```

#### 稼働中に確認する出力ファイル（すべて `logs/` 配下、Git 管理外）

* `logs/paper_fills.jsonl` — 仮想約定・決済履歴（1 行 1 JSON）
* `logs/paper_state.json` — 現在の仮想ポジション・実現損益（再起動時に自動復元）
* `logs/risk_state.json` — 最高資産（HWM）・日次基準資産・キルスイッチ停止状態

> **ペーパートレードを初期残高からやり直したい場合**: プロセス停止後、`logs/paper_state.json` と `logs/risk_state.json` を削除して再起動する。

---

### 手順 10: 実口座運用への移行（十分検証できた後のみ）

ペーパートレードで十分な期間・成績・安定性を確認できた後のみ、実口座モードへ切り替える。誤発注防止のため、`--mode live` に加えて `--confirm-live` の明示指定と `.env` の API キー設定が必須となる。

```powershell
uv run --no-sync fx-quant-lab trade --mode live --strategy ma_cross --timeframe 1m --confirm-live
```

---

## アーキテクチャ

```text
fx-quant-lab/
├── config/                  # YAML設定ファイル（通貨ペア・リスク・執行設定）
├── data/                    # ローカル時系列データ（Parquet / DuckDB, Git管理外）
├── logs/                    # 構造化ログ・ペーパー約定履歴・状態JSON（Git管理外）
├── src/fx_quant_lab/
│   ├── config.py            # YAML + .env 統合設定ローダー
│   ├── logging.py           # structlog 構造化ログ設定（UTC）
│   ├── models/              # 共通ドメインモデル（Tick, OHLCBar, Signal）
│   ├── connectors/          # Connector Layer（業者別 WebSocket / REST アダプター）
│   ├── storage/             # Storage Layer（Parquet / DuckDB 永続化・リサンプリング）
│   ├── research/            # Research Layer（特徴量・BaseStrategy・バックテスト・WFA）
│   ├── execution/           # Execution Layer（リスク管理・ペーパー/実口座執行・ランナー）
│   ├── monitoring/          # Monitoring Layer（Discord / Slack Webhook 通知）
│   ├── ingestion.py         # リアルタイムデータ収集パイプライン
│   └── cli.py               # 統合 CLI（fx-quant-lab）
├── tests/                   # pytest テストスイート
└── AGENTS.md                # AI エージェント向け開発規約・ワークフロー定義
```

