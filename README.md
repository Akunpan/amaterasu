<p align="center">
  <img src="docs/assets/amaterasu_banner.jpg" alt="AMATERASU — Native C++20 / CUDA Inference Engine for Qwen4-35B-A3B" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/Akun777/Qwen4-35B-A3B-AMATERASU"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Pre--Quantized%20Models-ffd21e.svg" alt="Hugging Face Models" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-f5a623.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/CUDA-sm__89%20(RTX%204000)-76b900.svg" alt="CUDA sm_89" />
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B-e84a27.svg" alt="Qwen4-35B-A3B" />
  <img src="https://img.shields.io/badge/Platform-Windows%20x64-0078d4.svg" alt="Windows x64" />
</p>

# AMATERASU — High-Speed CUDA/C++20 Inference Engine for Qwen4-35B-A3B (RTX 40-Series / `sm_89`)

**AMATERASU** は、NVIDIA RTX 4000 シリーズ（Ada Lovelace / `sm_89`：RTX 4060 8GB 〜 RTX 4090 24GB）向けにゼロから設計された、自己完結・高効率のローカル LLM 推論エンジン＆自律コーディングハーネスです。

端末の GPU / VRAM / RAM を自動検出し、**RTX 4090 (24GB) ではフル VRAM 常駐＋MTP 投機デコードで 298〜440+ tok/s（DriftGuard 時 JP 316+ tok/s、コード編集バースト最大 1,105 tok/s）**、**RTX 4080 / 4070 / 4060 (8GB〜16GB) では MoE 層の自動 VRAM/RAM ハイブリッド配置＆ 3-bit Block-GPTQ により OOM ゼロで動作**します。

## 主な特徴

- **全カーネル `0B spill` の Ada (`sm_89`) 専用 CUDA/C++20 エンジン**
  - `RHT-1024 / RHT-512` 回転＋`INT3 (3.25 bpw)` / `INT4 (4.25 bpw)` / `FP8` / `FP16` 混在 MoE カーネル、Gated DeltaNet (GDN)、Qwen Sparse Attention (QSA / TQ4 4-bit KV)、Gated Residual、CUDA Graph フルキャプチャ対応。
- **端末自動検出 & MoE VRAM/RAM ハイブリッド配置**
  - 起動時に空き VRAM とシステム RAM を自動検出し、Non-MoE（Attn/GDN/QSA/Shared/LM_head）と上位 `N` 層の MoE を VRAM に常駐、溢れた MoE 層のみ 1 層単位で Zero-Copy Pinned Host RAM へ自動配置（`embed_tokens` および 39GB N-gram PLE テーブルは常に VRAM 0 GB）。
- **超高精度 RCO 最適配分 & 3-bit Block-GPTQ 量子化**
  - 24GB 向け `hq-fast-v3`（`20.85 GB`）は対 BF16 Teacher **PPL 保持率 99.74%**、AA-Hard 90 問単発 **`77.8%`**。
  - 8〜16GB 向け `16gb-i3`（`15.37 GB`）は 16GB VRAM に全 40 層完全常駐、8GB GPU + 16GB RAM でも自動ハイブリッド動作。
- **OpenAI 互換 HTTP/SSE API（`tool_calls` JSON 対応）＋ 自律コーディング CLI (`code`)**
  - `/v1/chat/completions`（SSE ストリーミング・OpenAI 厳密 `tool_calls` JSON 変換対応 → **Cline / Roo Code / OpenCode / Aider** 等の外部コーディングエージェントと直結可能）、`/v1/chat/batch`, `/v1/chat/fork`, `/v1/models`, マルチターン Prefix Cache (`PrefixSlot`), Auto-Park/Wake 対応。
- **完全ポータブル隔離設計**
  - モデル・HuggingFace/CUDA キャッシュ・ビルド成果物・ベンチ履歴はすべて `workspace/` 配下に隔離されます。

## RTX 4000 シリーズ対応表（自動最適化）

|GPU 帯|VRAM|推奨モデル|動作モード（自動選択）|推奨システム RAM|
|:-|:-:|:-|:-|:-:|
|**RTX 4090**|24 GB|**`hq-fast-v3.ama`** (`20.85 GB`)|`40/40` 層 VRAM 常駐 + `KV8 (FP8, res=16384, max_ctx=262K)` + MTP + DF11 PLE|32 GB+|
|**RTX 4080 / 4070 Ti Super / 4060 Ti 16GB**|16 GB|**`16gb-i3.ama`** (`15.37 GB`)|`40/40` 層 VRAM 常駐 + `KV4` + MTP|32 GB+ *(16GB 可)*|
|**RTX 4070 / 4070 Super / 4070 Ti**|12 GB|**`16gb-i3.ama`** (`15.37 GB`)|自動ハイブリッド（約 `24/40` 層 VRAM + `16` 層 RAM）|16〜32 GB|
|**RTX 4060 / 4060 Laptop**|8 GB|**`16gb-i3.ama`** (`15.37 GB`)|自動ハイブリッド（約 `13/40` 層 VRAM + `27` 層 RAM）|**16 GB+** *(INT4 版は 32GB+)*|

## ベンチマーク実測（RTX 4090, Qwen4-35B-A3B）

### 推論速度（RTX 4090 / `40/40 VRAM` 常駐 / `kv=8b` / `df11.amaple` / `MTP k4+dk35`）

|モデル / モード|条件|日本語 Decode|コード生成 Decode|数学推論 Decode|特記事項|
|:-|:-|-:|-:|-:|:-|
|**`hq-fast-v3.ama`** *(既定 / Bit-Exact)*|`T=0.0` (Greedy)|**298.3 tok/s** *(tau=2.21)*|**382.3〜438.5 tok/s** *(tau=3.98)*|**442.5 tok/s** *(tau=4.54)*|非圧縮 PLE 比 100% Bit-Exact・速度劣化ゼロ|
|**`hq-fast-v3.ama`** *(既定 / サンプリング)*|`T=0.6`, 512 tok|**264.7 tok/s** *(prefill 46.6ms)*|**390.7 tok/s** *(prefill 46.4ms)*|**376.9 tok/s** *(prefill 55.9ms)*|`VRAM=23.26/23.99 GB`, `max_ctx=262,144`|
|**`hq-fast-v3.ama`** + **`--drift-guard 1`** *(LuckySpec)*|`T=0.0` (Greedy)|**316.8 tok/s** *(+6.2%, tau=2.39)*|**385.6 tok/s**|**441.7 tok/s**|保護語彙マスク＋累積ズレ予算で正答率維持|
|**`hq-fast-v3.ama`** *(64K Suffix Cache 編集バースト)*|`T=0.0` (既存コード編集)|—|**1,105.8 tok/s** *(tau=23.35)*|—|`394 tok / 0.51s`（セッション跨ぎ Suffix Automaton）|
|**`hq-fast-v3.ama`** + **`--moe-topk 16`** *(知能ブースト)*|`T=0.0`, `low`|209.3 tok/s|309.4 tok/s|326.5 tok/s|難問 6 問: **`3/6 → 5/6 (83.3%)`**, 完了時間 **`-10.3%`**|
|**`16gb-i3.ama`** *(3-bit Block-GPTQ, `15.37 GB`)*|`T=0.6`, `40/40 VRAM`|**261〜268 tok/s**|**392〜421 tok/s**|**414.8 tok/s**|`6.81 ms/step`, 16GB GPU 完全常駐|

- **DFloat11 可逆 `.amaple` (Engram / PLE) 圧縮**: `38.15 GiB → 25.49 GiB`（**`-33.2%` 削減**・圧縮 `26.9s`・`10.592 bits/elem`）。非圧縮 FP16 PLE と **JP / Code ともに 100% Bit-Exact 一致**・速度劣化ゼロ。

### 長コンテキスト・Prefill / Decode / TTFT（RTX 4090 / `PREFILL_M=2048` + QSA Union FlashPrefill）

|入力長|TTFT / Prefill 時間|Prefill スループット|直後 Decode 速度|Needle 検索 / 備考|
|:-|-:|-:|-:|:-|
|**短文 (~50 tok)**|**32.9〜46.6 ms**|—|**298.3〜316.8 tok/s**|`hq-fast-v3.ama` (`kv=8b`, `df11.amaple`)|
|**5K (5,008 tok)**|**464.6 ms**|**10,778 tok/s**|**224.5 tok/s**|`M=2048` 16 倍数チャンク + GDN WY 融合|
|**6K (6,001 tok)**|**482.8 ms**|**12,429 tok/s**|**425.7 tok/s**|VRAM 常駐域 (`res=16384`)|
|**10K (9,948 tok)**|**872.1 ms**|**11,406 tok/s**|**215.4 tok/s**|**Needle PASS** (`AURORA-9427-KILN`)|
|**16K (15,882 tok)**|**1,423.1 ms**|**11,160 tok/s**|**109.7 tok/s**|VRAM 常駐域上限 (`res=16384`, `tau=2.17`)|
|**20K (~20,000 tok)**|**3,883.2 ms**|**5,240 tok/s**|—|**Needle PASS**（16K 超の Host Zero-Copy KV 退避域）|
|**32K (32,684 tok)**|**8,006.1 ms**|**4,082 tok/s**|**91.9 tok/s**|**Needle PASS** (`APEX-9374-DAWN`, `tau=2.24`, `kv=16b`)|

- **最大コンテキスト長**: `kv=8b`（FP8 KV, RTX 4090 既定）で **`262,144 tok` (256K)**、`kv=4b`（TQ4 KV）で最大 **`524,288 tok` (512K)** に対応（VRAM に直近 `16,384 tok` を常駐し、超過分は自動で Host Pinned Zero-Copy へ退避）。

### AA-Hard 90 問（GPQA-Diamond 25 / SuperGPQA-Hard 20 / AIME 25-26 25 / LiveCodeBench v6 20）

|モデル|サイズ *(VRAM Payload)*|条件|GPQA-D|SuperGPQA|AIME25/26|LCB-v6|**Overall**|平均速度|trunc|
|:-|:-:|:-|:-:|:-:|:-:|:-:|:-:|-:|:-:|
|**`hq-fast-v3.ama`** *(RCO: 4×I3 + 7×FP8 + 29×I4)*|20.85 GB *(19.90 GB)*|`high/16K, b1, MTP`|**88.0%**|**85.0%**|**88.0%**|**50.0%**|**77.8%**|230.7 tok/s|**0**|
|**`hq-fast-v3.ama`**|20.85 GB *(19.90 GB)*|`low/8K, b1, MTP`|80.0%|75.0%|72.0%|45.0%|**68.0%**|229.9 tok/s|**0**|
|**`16gb-i3.ama`** *(36×I3 + 4×I4)*|**15.37 GB** *(14.43 GB)*|`low/8K, b1, MTP`|80.0%|75.0%|76.0%|25.0%|**64.0%**|**289.3 tok/s**|**0**|
|`hq-fast.ama` *(Fork4 + Agentic)*|20.16 GB *(19.21 GB)*|`high/16K, fork=4, repair+fuzz`|88.0%|85.0%|84.0%|**65.0%**|**80.5%**|435.6 eff tok/s|22|

### 対 BF16 Teacher パリティ（3 ドメイン計測：Top-1 / Top-4 / KL Divergence / PPL 比）

|モデル|JP (Top-1 / KL / PPL比)|Code (Top-1 / KL / PPL比)|Math (Top-1 / KL / PPL比)|**平均 / 最大 KL**|**最大 PPL 比**|
|:-|:-:|:-:|:-:|:-:|:-:|
|**`hq-fast-v3.ama`** (`20.85 GB`)|91.39% / `0.0474` / `1.0026x`<br>*(Top-4: 99.49%)*|94.82% / `0.0273` / `1.0026x`<br>*(Top-4: 99.89%)*|96.55% / `0.0189` / `0.9956x`<br>*(Top-4: 99.94%)*|**`0.0312` / `0.0474`**|**`1.0026x` (保持 99.74%)**|
|**`16gb-i3.ama`** (`15.37 GB`)|91.13% / `0.0553` / `1.0012x`<br>*(Top-4: 99.49%)*|94.48% / `0.0314` / `1.0049x`<br>*(Top-4: 99.87%)*|95.87% / `0.0237` / `0.9913x`|**`0.0368` / `0.0553`**|**`1.0049x` (保持 99.52%)**|

### 日本語 簡体字・異言語・英語混入率（`T=0.6`, `MTP k4+dk35`）

|モデル / ガード設定|検証規模|非 Shift-JIS 漢字|異スクリプト|英語散文混入|平均速度|
|:-|:-:|:-:|:-:|:-:|-:|
|`hq-fast-v3.ama` (`--ja-guard off` 素のまま)|12 問 / 8,197 文字|9 文字 (**`0.110%`** / 5/12 応答)|—|—|218.5 tok/s|
|**`hq-fast-v3.ama` (`--ja-guard auto` 既定 / Universal Script Guard)**|**117 問 / 205,808 文字**|**4 文字 (`0.0019%`)**<br>*(簡体字 **0 文字 `0.000%`**, 全てJIS第3水準/正字)*|**0 文字 (`0.000%`)**|**0 件 (`0.000%`)**|**196.4 tok/s**|
|**`16gb-i3.ama` (`--ja-guard auto` 既定)**|12 問 / 8,285 文字|**0 文字 (`0.000%`)**|**0 文字 (`0.000%`)**|—|**260.4 tok/s**|

## クイックスタート（Windows / RTX 4000 シリーズ）

### 1. 必要環境
- Windows 10/11 (x64)
- NVIDIA RTX 4000 シリーズ GPU (`sm_89`) ＋ 最新ドライバ
- Python 3.10〜3.12 / Visual Studio 2022 Build Tools (C++20) / CUDA Toolkit 12.x〜13.x / Ninja

### 2. ハードウェア診断 & ビルド
```powershell
# 1) 端末スペック診断（GPU / sm_89 / VRAM / RAM と推奨設定を表示）
python -B qwen4/qwen4_portable.py doctor

# 2) Qwen4 CUDA/C++20 エンジンをビルド (workspace/bin/amaterasu_qwen4.exe & .dll)
python -B qwen4/qwen4_portable.py build
```

### 3. モデルの用意（Hugging Face からダウンロード）

変換・量子化済みのモデル一式（RTX 4090 向け `hq-fast-v3.ama` / 8–16GB 向け `16gb-i3.ama` / DFloat11 可逆圧縮 `.amaple` / `.amamtp` / Shortlist / BPE）を Hugging Face で公開しています：

👉 **[Akun777/Qwen4-35B-A3B-AMATERASU (Hugging Face)](https://huggingface.co/Akun777/Qwen4-35B-A3B-AMATERASU)**

```powershell
pip install -U huggingface_hub

# 一括ダウンロード（全モデル・DF11 PLE・MTP・Shortlist・BPE）
hf download Akun777/Qwen4-35B-A3B-AMATERASU --local-dir workspace/models
New-Item -ItemType Directory -Force -Path workspace/userdata | Out-Null
Move-Item workspace/models/qwen4_shortlist_mix_20k_i4.bin workspace/userdata/ -Force
```

<details>
<summary>VRAM に合わせて必要なモデルだけ個別に落とす場合 / 公式モデルからローカル変換する場合</summary>

```powershell
# 例: RTX 4090 (24GB) 向けのみダウンロード
hf download Akun777/Qwen4-35B-A3B-AMATERASU qwen4-35b-a3b-hq-fast-v3.ama qwen4-35b-a3b-df11.amaple qwen4-35b-a3b.amamtp bpe_merges.bin qwen4_shortlist_mix_20k_i4.bin --local-dir workspace/models

# 例: RTX 4060 / 4070 / 4080 (8-16GB) 向けのみダウンロード
hf download Akun777/Qwen4-35B-A3B-AMATERASU qwen4-35b-a3b-16gb-i3.ama qwen4-35b-a3b-df11.amaple qwen4-35b-a3b.amamtp bpe_merges.bin qwen4_shortlist_mix_20k_i4.bin --local-dir workspace/models

# （任意）公式 Qwen/Qwen4-35B-A3B から手元でローカル変換する場合:
python -B qwen4/qwen4_gptq.py --moe-bits 3 --keep-i4-layers 23,25,26,27 --gptq-dir workspace/userdata/qwen4_gptq_i3_packs --skip-convert
python -B qwen4/qwen4_portable.py convert --profile int4-safe --nonmoe-int4 gdn_mid --gptq-dir workspace/userdata/qwen4_gptq_i3_packs --out workspace/models/qwen4-35b-a3b-16gb-i3.ama
python -B qwen4/qwen4_portable.py compress-ple workspace/models/qwen4-35b-a3b-int4-gptq.amaple --out workspace/models/qwen4-35b-a3b-df11.amaple
```
</details>

### 4. サーバー起動（OpenAI 互換 API）
端末の VRAM / RAM に応じて `--kv-bits` / `--kv-resident` / `--moe-vram-layers` / `.amaple` / `.amamtp` が自動設定されます：
```powershell
python -B qwen4/qwen4_portable.py serve workspace/models/qwen4-35b-a3b-hq-fast-v3.ama
```
- OpenAI 互換エンドポイント: `http://127.0.0.1:8044/v1`（SSE ストリーミング・OpenAI `tool_calls` JSON 変換対応のため、Cline / Roo Code / OpenCode / Aider などの外部ハーネスからもそのまま接続可能）
- 知能ブーストモード（**Top-K 8 → 16 ＋ Watch Your Norms [EMNLP 2026 Eq. 4] ノルム自動補正**）:
  ```powershell
  python -B qwen4/qwen4_portable.py serve workspace/models/qwen4-35b-a3b-hq-fast-v3.ama --moe-topk 16
  ```
- 高速化オプション（**LuckySpec: CoPrune ＋ DriftGuard** / 既定 OFF）:
  ```powershell
  # DriftGuard 単体（保護語彙マスク＋累積ズレ上限つきの緩和受理、JP 316+ / CODE 385+ tok/s）
  python -B qwen4/qwen4_portable.py serve workspace/models/qwen4-35b-a3b-hq-fast-v3.ama --drift-guard 1

  # LuckySpec 両方 ON（CoPrune cap=20, kmin=4 ＋ DriftGuard）
  python -B qwen4/qwen4_portable.py serve workspace/models/qwen4-35b-a3b-hq-fast-v3.ama --luckyspec
  ```
  > **使い分けの目安**: `--moe-topk 16`（知能ブースト）と `--drift-guard 1` / `--luckyspec` は動作上の併用は可能ですが、MTP ドラフターが標準 `k=8` 分布で学習されているため、緩和受理を併用すると `k=16` の精度向上効果が薄れます（難問 6 問実測: `--moe-topk 16` 単体 `5/6 (83.3%)` vs 併用 `2/6〜3/6`）。**普段使い・高速重視は `k=8` ＋ `--drift-guard 1`、難問・知能最優先は `--moe-topk 16` 単体** の使い分けを推奨します。
- 手動オーバーライド例（擬似 8GB モードなど）:
  ```powershell
  python -B qwen4/qwen4_portable.py serve workspace/models/qwen4-35b-a3b-16gb-i3.ama --kv-bits 4 --moe-vram-layers 12 --mtp none
  ```

### 5. 自律コーディング CLI / ハーネス (`code`)
シェルから直接対話・自律コーディングハーネスを起動できます（ローカル API サーバー起動後に実行）：
```powershell
python -B amaterasu_portable.py code --url http://127.0.0.1:8044/v1
```

## 動作確認済み環境 & トラブルシューティング

> 本リポジトリは個人開発の実験的プロジェクト（MIT License / AS IS）です。以下の環境でビルド・実機動作を確認しています：
> **Windows 11 (x64) / NVIDIA RTX 4090 (sm_89, 24GB VRAM) / CUDA Toolkit 12.x〜13.x / Visual Studio 2022 Build Tools (C++20) / Python 3.12**

- **ビルド時に `cl.exe` や `nvcc` が見つからない場合**:
  - Visual Studio 2022 Build Tools（「C++ によるデスクトップ開発」）および CUDA Toolkit をインストールし、`python -B qwen4/qwen4_portable.py doctor` で環境を確認してください。
- **起動時に VRAM 不足（OOM）または極端に遅くなる場合**:
  - 他のアプリが VRAM を占有していないか確認し、`--kv-bits 4` や `--moe-vram-layers 12`（8GB/16GB 向け）を指定してください。
- **RAM 32GB 環境で `.amaple` (38.15 GiB) が収まらない場合**:
  - `compress-ple` で DFloat11 可逆圧縮版（`25.49 GiB`）を作成しておくと、`serve` 時に自動で優先ロードされます。

## ディレクトリ構成

```text
amaterasu/
├── qwen4/
│   ├── core/               # Qwen4 C++20/CUDA 推論エンジン (sm_89, 0B spill)
│   ├── hw_profile.py       # GPU/VRAM/RAM 自動検出 & RTX 4000 ティア推奨プロファイル
│   ├── qwen4_portable.py   # ビルド・変換・doctor・自動最適 serve CLI
│   └── qwen4_gptq.py       # 3-bit / 4-bit Block-GPTQ & BF16 Teacher パリティ評価
├── amaterasu_agent/        # 自律コーディングハーネス・CLI・3階層メモリ・MCP Hub
├── amaterasu_bench/        # AA-Hard 90問・自動ベンチマークスイート
├── amaterasu_portable.py   # 自律コーディング CLI (`code`) & ハーネス統合ランチャー
├── LICENSE                 # MIT License
└── workspace/              # モデル・キャッシュ・ビルド成果物の隔離領域 (.gitignore 対象)
```

## ライセンス

[MIT License](LICENSE)
