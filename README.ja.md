[English](README.md) | **日本語**

# ADLIB

日本語の言語特性を考慮したASR（音声認識）評価ベンチマークフレームワーク。

表記揺れ、コードスイッチング、4つの文字体系の混在など、英語にはない日本語固有の課題を正しく評価します。

## ドメイン

| ドメイン | 説明 | 状態 |
|---|---|---|
| [devterm](domains/devterm/) | ソフトウェア開発用語 | v1.0.0 |

## クイックスタート

### 1. インストール

```bash
git clone https://github.com/holotherapper/adlib
cd adlib
pip install .
```

### 2. データセットをダウンロード

ドメインごとの音声ファイルはHuggingFaceで配布しています。

```bash
pip install huggingface-hub
hf download holotherapper/adlib-devterm --repo-type dataset --local-dir domains/devterm/dataset/ --include "data/audio/*"
```

### 3. モデルの推論結果を用意

JSONL形式で `id` と `text` フィールドを含むファイルを作成します。

```jsonl
{"id": "dev-0000", "text": "Dockerのコンテナをデプロイした。"}
{"id": "dev-0001", "text": "Next.jsでApp Routerを使う。"}
```

### 4. 評価を実行

```bash
adlib predictions.jsonl --test-cases domains/devterm/dataset/test_cases.jsonl --model-name "your-model"
```

## 指標

### CER（Character Error Rate）

正解テキスト（reference）とモデル出力の文字レベルの誤り率。低いほど良い。

- マイクロ平均（全テストケースの文字をプールして算出）
- flexible termの置換を適用後に計算
- Bootstrap 95% CI（B=10,000, seed=42）

### Term Accuracy

技術用語がモデル出力に正しく含まれているかの正解率。高いほど良い。

| タイプ | 説明 | 例 |
|---|---|---|
| **exact** | 英語表記のみ正解 | `Docker`, `useEffect`, `package.json` |
| **flexible** | 英語/カタカナどちらも正解 | `deploy`/`デプロイ`, `component`/`コンポーネント` |

### Composite Score

```
Composite = 0.4 × (1 - CER) + 0.6 × Term Accuracy
```

## 正規化ルール

**正規化するもの:**
- NFC正規化（合成文字の統一）
- 改行の除去
- flexible termのalternative置換（CER計算前のみ）

**正規化しないもの（=評価対象）:**
- 句読点（、。！？）
- 空白の有無・位置
- 大文字/小文字の区別
- 全角/半角の区別
- 長音符の有無（サーバー vs サーバ）

## 新しいドメインの追加

`domains/` 配下に新しいディレクトリを作成し、`config/` と `dataset/` を配置してください。評価エンジン（`adlib/`）はドメインに依存しません。

```
domains/
├── devterm/     ← 技術用語（現在）
├── medical/     ← 医療用語（将来）
└── general/     ← 汎用（将来）
```

用語リストはコミュニティからのPRで追加・削除できます。

## テストの実行

```bash
python -m pytest tests/ -v
```

## ライセンス

- **コード**（`adlib/`、`tests/`）: Apache License 2.0
- **データ**（`domains/`）: CC BY-NC-SA 4.0

データの商用利用については別途ライセンスが必要です。
