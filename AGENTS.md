# AGENTS.md — fx-quant-lab

`fx-quant-lab` は Python 3.11+（開発環境: 64-bit CPython 3.12）ベースの個人向け FX クオンツ開発・検証・運用基盤です。
AI エージェントはこのリポジトリで設計・実装・テスト・リファクタリングを行う際、以下の規約と制約を厳守してください。

---

## 1. アーキテクチャとレイヤー責務

`src/fx_quant_lab/` は 4 つのレイヤー + 共通基盤で構成されています（NFR-06: アダプターパターンによる疎結合）。

| パス | レイヤー / 責務 | 依存ルール |
| --- | --- | --- |
| `models/` | 共通ドメインモデル（`Tick`, `OHLCBar`, `Signal`, `OrderSide`） | 他レイヤーに依存しない |
| `config.py`, `logging.py` | YAML + `.env` 設定読み込み、`structlog` UTC 構造化ログ | 共通基盤 |
| `connectors/` | **Connector Layer**: 業者別 WebSocket / REST 接続（`BaseMarketDataConnector`, `GmoFxConnector`, `TickValidator`） | `models/` のみ依存。戦略・バックテスト層に依存しない |
| `storage/` | **Storage Layer**: Parquet パーティション永続化・Polars リサンプリング・DuckDB SQL（`BaseMarketDataStore`, `ParquetMarketDataStore`） | `models/` に依存 |
| `research/` | **Research Layer**: 因果的特徴量・`BaseStrategy`・ベクトル化バックテスト・評価指標・WFA | 業者固有コード（`connectors/gmo_fx.py` 等）を絶対に import しない |
| `execution/` | **Execution Layer**: リスク管理（ATRサイジング・キルスイッチ）・`PaperExecutor`・`GmoFxLiveExecutor`・`TradingRunner` | `BaseMarketDataConnector` / `BaseStrategy` / `BaseExecutor` 等の抽象インターフェース経由で連携 |
| `monitoring/` | **Monitoring Layer**: Discord / Slack Webhook 通知（`BaseNotifier`, `CompositeNotifier`） | 機密 URL をログへ出力しない |
| `ingestion.py`, `cli.py` | 収集パイプラインおよび CLI エントリポイント（`fx-quant-lab`） | 各レイヤーを組み立てる（Composition Root） |

---

## 2. 開発環境・コマンド

* **パッケージ管理**: `uv`（`pyproject.toml` + `uv.lock`）
* **重要（Windows環境）**: ローカルの `uv` が 32-bit 版の場合、デフォルトで 32-bit Python が選ばれ `polars`/`duckdb`/`pyarrow` のビルドが失敗します。仮想環境の構築・依存同期時は必ず **64-bit Python 3.12** を明示してください。

```bash
# 依存関係の同期（開発ツール込み）
uv sync --dev --python cpython-3.12.14-windows-x86_64-none

# 品質チェック・テスト（変更後は必ず全通過を確認）
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy src tests
uv run --no-sync pytest
```

* `pyproject.toml` で `mypy` は `strict = true`、`ruff` は `line-length = 100` に設定されています。
* `pytest` の `addopts` には Windows 上の Polars 2.x SEH 誤検知回避のため `-p no:faulthandler` を設定済みです。

---

## 3. クオンツ・運用システム固有の厳守ルール（MUST / NEVER）

### 3.1 タイムゾーン統一（FR-06）
* **MUST**: すべての内部タイムスタンプ（モデル・Parquet・DuckDB・ログ・戦略計算）は **UTC（timezone-aware）** で統一する。
* **MUST**: JST（`Asia/Tokyo`）への変換は CLI 表示・レポート出力レイヤーでのみ行う。
* **NEVER**: naive な `datetime` をモデルやストレージへ渡さない。

### 3.2 ルックアヘッドバイアス防止（NFR-04）
* **NEVER**: 特徴量生成（`research/features.py`）や戦略（`BaseStrategy.generate_signals`）で未来の行（`shift(-1)`、全期間平均・標準偏差等）を参照しない。
* **MUST**: バックテストの1バー遅延執行（バー `t` の確定終値シグナル → バー `t+1` の始値で執行）およびリアルタイム実行時の「確定済みバーのみ評価」を維持する。
* **MUST**: 新規戦略を追加したら、必ず `verify_no_lookahead(strategy, bars)` をテストスイートに含める。

### 3.3 取引コスト・過学習防止（FR-08, FR-09, NFR-05）
* **MUST**: バックテストは常にスプレッド・スリッページ・スワップを考慮した `BacktestEngine` を使用する。
* **NEVER**: 全期間インサンプル最適化のみで戦略を採用しない。`train_test_split_bars` または `WalkForwardAnalyzer` によるアウトオブサンプル検証を行う。
* **MUST**: バックテスト・特徴量計算は Polars / NumPy によるベクトル化を維持し、1年分1分足（約37万行）が数秒以内で完了する性能（NFR-05）を劣化させない。

### 3.4 外部API・耐障害性（NFR-01, NFR-02, NFR-03）
* **MUST**: GMOコインFX Public WebSocket の `subscribe` / `unsubscribe` は **1秒1回上限** を厳守する（`subscribe_interval_sec >= 1.05`）。
* **MUST**: 週末の市場クローズや定期メンテナンス（`/public/v1/status` != `"OPEN"`）をエラーとして異常終了させず、待機・自動復帰させる。
* **MUST**: Parquet 書き込みは一時ファイル経由のアトミック置換（`_atomic_write_parquet`）を維持する。

### 3.5 セキュリティ・実発注安全装置（NFR-07, FR-13）
* **NEVER**: `.env`、APIキー、シークレット、Webhook URL をコード・設定YAML・テスト・Gitコミット・ログ出力に含めない（必ず `pydantic.SecretStr` 経由で `.env` から読む）。
* **NEVER**: `GmoFxLiveExecutor` のデフォルト `enable_live_trading=False` や CLI の `--confirm-live` 安全ロックを外さない。
* **NEVER**: `RiskManager` の日次損失上限・最大ドローダウンによるキルスイッチをバイパスしない。

---

## 4. Git・コミット・GitHub ワークフロールール

### 4.1 Issue / PR ワークフロー
* **MUST**: コードやドキュメントを変更する前に、GitHub に **Issue を作成** すること。
* **MUST**: 変更実施後に Issue 未作成であることに気づいた場合は、速やかに Issue を作成し、作業ブランチへのコミットから **Pull Request（PR）の作成・マージまで完了** させること。
* **MUST**: デフォルトブランチへ直接コミット・マージせず、必ずトピックブランチから PR を経由してマージすること。

### 4.2 コミット粒度・メッセージ規約
* **MUST**: **アトミックコミット** を徹底し、1コミットに1つの論理的変更のみを含めること（無関係な変更・リファクタリング・機能追加を混在させない）。
* **MUST**: **Conventional Commits** に従うこと（`<type>(<scope>): <subject>` または `<type>: <subject>`）。
* **MUST**: **日本語** で記述し、文体は **常体（だ・である調）** にすること。
* **MUST**: **本文（body）は省略しないこと**（変更の背景・目的・主な変更内容を必ず記載する）。
* **MUST**: **フッター（footer）は省略すること**（`Closes #1` や `Refs:` 等のフッターはコミットメッセージに含めず、Issue との紐づけは PR 本文側で行う）。

```text
feat(research): ウォークフォワード検証エンジンを追加

単純な全期間最適化による過学習を防ぐため、時系列順のIS/OOS分割および
ローリング／エクスパンディング対応のウォークフォワード分析機能を実装した。
各フォールドでインサンプルのみからパラメータを選定し、アウトオブサンプルを
連結評価できるようにした。
```

---

## 5. 変更時の完了条件（Definition of Done）

コードを編集・追加したら、完了報告前に必ず以下をすべて実行し、エラー・警告ゼロを確認してください：
1. `uv run --no-sync ruff check .`
2. `uv run --no-sync ruff format --check .`
3. `uv run --no-sync mypy src tests`
4. `uv run --no-sync pytest`
