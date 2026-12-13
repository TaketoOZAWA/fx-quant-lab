# Cline Rules for fx-quant-lab

詳細仕様はリポジトリルートの `AGENTS.md` を正（Single Source of Truth）として参照してください。

## 作業時の必須チェックリスト
1. **レイヤー境界の遵守**:
   - `research/` から `connectors/` 固有実装を import しない。
   - 業者変更の影響は `connectors/` または `execution/gmo_fx_live.py` に閉じ込める。
2. **データ・クオンツ安全性**:
   - タイムスタンプは内部すべて UTC（tz-aware）。JST 変換は表示時のみ。
   - 新規の特徴量・戦略は未来データを一切参照しないこと。新規戦略には必ず `verify_no_lookahead` のテストを追加する。
   - 過学習検証は `WalkForwardAnalyzer` または時系列 IS/OOS 分割を用いる。
3. **運用・セキュリティ**:
   - 機密情報（APIキー・Webhook URL）は `.env` + `SecretStr` のみ使用し、ログや Git に絶対に出さない。
   - 実口座発注の安全ロック（`enable_live_trading=False` / `--confirm-live`）および `RiskManager` のキルスイッチを絶対に無効化しない。
   - GMOコイン WebSocket の購読間隔（1秒1回制限）を破らない。
4. **Git / コミット / GitHub ワークフロー**:
   - 変更前に GitHub Issue を作成する（変更後に未作成の場合は即座に Issue を作成し、PR 作成・マージまで完了させる）。
   - マージは必ず作業ブランチから PR 経由で行う。
   - **アトミックコミット** を徹底する（1コミット＝1つの論理的変更）。
   - コミットメッセージは **Conventional Commits** 形式、**日本語・常体（だ・である調）**、**本文（body）は省略しない**、**フッター（footer）は省略する**。
5. **コマンド実行ルール（Windows 環境）**:
   - 依存追加・同期: `uv sync --dev --python cpython-3.12.14-windows-x86_64-none`
   - タスク完了前に必ず以下をすべてパスさせること:
     - `uv run --no-sync ruff check .`
     - `uv run --no-sync ruff format --check .`
     - `uv run --no-sync mypy src tests`
     - `uv run --no-sync pytest`
