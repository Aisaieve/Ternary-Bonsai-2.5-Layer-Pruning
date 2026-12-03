# Bonsai 2.5 去层与评测脚本合集

配套文档：`bonsai25_pruning_report.md`（同目录）。本文件只放可执行脚本与命令，不放结论。

生成日期：2026-12-02　｜　环境：Windows + PowerShell 7，Python 3.13.18，CUDA 13.2

---

## 0. 前置约定

| 项 | 值 |
| :--- | :--- |
| 项目根（文档 / 数据 / 脚本） | `C:\Users\Administrator\Documents\Bonsai 2.5 PTQ_1 ITEM` |
| 仓库根 | `D:\llama-prism`（PrismML llama.cpp fork，HEAD `43f31f400`，build `b12262-43f31f400`） |
| 二进制 | `D:\llama-prism\build\bin\Release\{llama-perplexity, llama-cli, llama-bench, llama-server}.exe` |
| 模型目录 | `D:\llama-prism\Bonsai`（体积大，不进文档目录） |
| 评测产物 | `D:\llama-prism\Bonsai\kld`（教师 logits bin） |
| gguf-py | `D:\llama-prism\gguf-py`（**必须**加进 `PYTHONPATH`，否则 `import gguf` 失败） |
| 依赖 | `pyarrow` 26.0.1（读 parquet）、`numpy` |

## 0.1 目录布局（v5.0 起）

v5.0 把全部数据与脚本从工作目录搬进了项目，模型仍留在 `D:\llama-prism\Bonsai`（几十 GB，不进文档目录）：

```text
<项目根>\
├── README-24B.md / README-24B-EN.md      模型卡
├── TECHNICAL_REPORT_CN.md / _EN.md       技术报告（§28 = 终局四问）
├── bonsai25_pruning_report.md            总报告（§32 = 终局四问）
├── REPRODUCTION.md                       本文件
├── data\
│   ├── corpora\      wiki.test.raw（1,292,013 B）、hellaswag_val_full.txt（7,770,677 B）
│   ├── mmlu\         mmlu_all_test.parquet（14,042 题）、mmlu_subjects.csv（57 学科分类）、
│   │                mmlu_*.json（逐题预测，14 个检查点）、mmlu_*.txt（汇总）
│   ├── hellaswag\    hs2_*.txt（1204 题逐题累计正确率）
│   ├── rp\           roleplay-bench：README、seeds、adversarial_seeds、rubric、runs\*.json
│   ├── probes\       stop3.jsonl（1454 有效行）、ingen.jsonl、sharp.jsonl
│   │   └── voided\   作废两版数据，**禁止引用**（见该目录 README）
│   ├── style\        style2_*.json（风格探针，5 个检查点 × 40 条）
│   └── toolbench\    results_*.json（工具调用 26 题）
└── scripts\
    ├── gguf_prune.py / lora_prune.py / lora_validate.py     构建与校验
    ├── mmlu_score.py / mmlu_subjects.py / prune_search.py   评测
    ├── run_*.ps1                                            批处理（本轮实际使用）
    ├── pathprobe\ rpbench\ styleprobe\ toolbench\           分析与探针
    ├── voided\     作废方法的脚本（保留以便解释 voided 数据）
    └── _tools\     文档加工用的一次性小工具
```

脚本内的路径已按此布局改写，直接 `python <项目根>\scripts\...` 即可运行；只依赖 `PYTHONPATH` 与 `D:\llama-prism` 的二进制和模型。

每次新开 PowerShell 都要先：

```powershell
Set-Location 'D:\llama-prism'
$env:PYTHONPATH = 'D:\llama-prism\gguf-py'
$root = 'C:\Users\Administrator\Documents\Bonsai 2.5 PTQ_1 ITEM'
```

两个长跑注意点（都是实测踩出来的）：

- `llama-perplexity` 的长任务（HellaSwag / MMLU / KLD）**不能放在前台工具调用里**，外层 300 s 上限会把子进程一起杀掉；用 `run_in_background` 或 `Start-Process` 脱离。
- 语音/工具环境里 `-f` 传文件路径时，路径必须用单引号包住，且不要在同一个参数里混用 `@(...)` 数组，多模型要写多次 `-m`。

---

## 1. `gguf_prune.py` —— 结构化去层（核心脚本）

作用：从 PTQ1_0 三值 GGUF 里删掉整块 `blk.N.*`，重编号存活张量，改 `qwen35.block_count`，重建 `prism.hadamard.weight_names`，并显式写 `qwen35.attention.recurrent_layers`。**量化字节原样搬运，不做任何反量化/重量化。**

```python
#!/usr/bin/env python3
"""Structural layer pruning for PrismML PTQ1_0 ternary hybrid-attention GGUFs.

usage: python gguf_prune.py SRC DST --drop 24,25,26,27,28,29,30,31 [--name X] [--label 24B]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time

import numpy as np

import gguf
from gguf.constants import GGUFValueType


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--drop", required=True, help="comma separated block indices to remove")
    ap.add_argument("--name", default=None, help="general.name for the output")
    ap.add_argument("--label", default=None, help="general.size_label for the output")
    ap.add_argument("--no-sha", action="store_true")
    args = ap.parse_args()

    drop = sorted({int(x) for x in args.drop.split(",") if x.strip() != ""})
    log(f"reading {args.src}")
    r = gguf.GGUFReader(args.src, "r")

    fields = r.fields
    n_old = int(fields["qwen35.block_count"].contents())
    interval = int(fields["qwen35.full_attention_interval"].contents()) if "qwen35.full_attention_interval" in fields else 4
    if any(i < 0 or i >= n_old for i in drop):
        raise SystemExit(f"drop indices out of range 0..{n_old-1}")

    remap: dict[int, int] = {}
    j = 0
    for i in range(n_old):
        if i in drop:
            continue
        remap[i] = j
        j += 1
    n_new = j
    log(f"{n_old} blocks -> {n_new} blocks, dropping {drop}")

    blk_re = re.compile(r"^blk\.(\d+)\.(.+)$")

    def rename(name: str) -> str | None:
        m = blk_re.match(name)
        if not m:
            return name
        old = int(m.group(1))
        if old in drop:
            return None
        return f"blk.{remap[old]}.{m.group(2)}"

    log("opening writer")
    writer = gguf.GGUFWriter(args.dst, None, use_temp_file=False)

    # tensors first: GGUFWriter refuses add_tensor once the file is open
    kept = 0
    skipped = 0
    for t in r.tensors:
        new = rename(t.name)
        if new is None:
            skipped += 1
            continue
        writer.add_tensor(new, t.data, raw_dtype=t.tensor_type)
        kept += 1
    log(f"tensors kept {kept}, dropped {skipped}")

    # metadata, copied type-exactly
    override = {
        "qwen35.block_count",
        "prism.hadamard.weight_names",
        "general.name",
        "general.size_label",
    }
    for k, f in fields.items():
        if k.startswith("GGUF.") or k in override:
            continue
        vt = f.types[0]
        st = f.types[1] if len(f.types) > 1 else None
        val = f.contents()
        if vt == GGUFValueType.ARRAY and st == GGUFValueType.STRING:
            val = [str(x) for x in val]
        writer.add_key_value(k, val, vt, st)

    writer.add_key_value("qwen35.block_count", n_new, GGUFValueType.UINT32)

    names = [str(x) for x in fields["prism.hadamard.weight_names"].contents()]
    new_names = []
    for nm in names:
        nn = rename(nm)
        if nn is not None:
            new_names.append(nn)
    writer.add_key_value("prism.hadamard.weight_names", new_names, GGUFValueType.ARRAY, GGUFValueType.STRING)
    log(f"hadamard weight_names {len(names)} -> {len(new_names)}")

    if args.name:
        writer.add_key_value("general.name", args.name, GGUFValueType.STRING)
    if args.label:
        writer.add_key_value("general.size_label", args.label, GGUFValueType.STRING)

    # 1 = linear attention (gated delta net), 0 = full attention
    rec_old = [0 if (i + 1) % interval == 0 else 1 for i in range(n_old)]
    rec_new = [rec_old[i] for i in range(n_old) if i not in drop]
    writer.add_key_value("qwen35.attention.recurrent_layers", rec_new, GGUFValueType.ARRAY, GGUFValueType.INT32)
    log(f"recurrent_layers written: {sum(rec_new)} linear / {n_new - sum(rec_new)} full")

    log("writing file")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size = os.path.getsize(args.dst)
    log(f"done: {args.dst} ({size:,} bytes)")
    if not args.no_sha:
        log(f"sha256 {sha256(args.dst)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

用法（已实测，5.99 GB 输入约 20 秒）：

```powershell
python gguf_prune.py `
  Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf `
  Bonsai\Ternary-Bonsai-2.5-24B-PTQ1_0.gguf `
  --drop 9,10,15,16,17,28,29,31 --name Ternary-Bonsai-2.5-24B --label 24B
```

三个必须记住的坑：

1. **`offsets` 键要用重命名后的名字**，否则新的 tensor-info 段偏移对不上，加载时报 "invalid tensor offset"。
2. **`r.fields` 里有 `GGUF.version` / `GGUF.tensor_count` / `GGUF.kv_count` 三个伪键**，必须过滤，否则写出来是多三个非法 KV。
3. **`recurrent_layers` 的方向容易写反**：llama.cpp 里 `1 = 线性注意力（SSM）`、`0 = full attention`，判定是 `(i+1) % interval == 0` 为 full。写反了模型能加载但输出全是乱码，PPL 会飙到几十。

自检（写完必跑）：

```powershell
python -c "import gguf; r=gguf.GGUFReader(r'Bonsai\新文件.gguf','r'); print(len(r.tensors), r.fields['qwen35.block_count'].contents(), list(r.fields['qwen35.attention.recurrent_layers'].contents())[:8])"
```

本轮实际跑过的四条命令（都已落盘，产物仍在 `Bonsai`）：

```powershell
# 24B v1：56 层，745 张量，5,315,520,288 B
python gguf_prune.py Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Bonsai\Ternary-Bonsai-2.5-24B-PTQ1_0.gguf --drop 9,10,15,16,17,28,29,31 --name Ternary-Bonsai-2.5-24B --label 24B

# 22B：52 层，693 张量，4,971,940,192 B
python gguf_prune.py Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Bonsai\Ternary-Bonsai-2.5-22B-PTQ1_0.gguf --drop 9,10,14,15,16,17,28,29,30,31,32,33 --name Ternary-Bonsai-2.5-22B --label 22B

# 24B v2（cyc_c6c7，整周期，已废弃、文件已删，命令留档）
python gguf_prune.py Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Bonsai\Ternary-Bonsai-2.5-24B-v2-PTQ1_0.gguf --drop 24,25,26,27,28,29,30,31 --name Ternary-Bonsai-2.5-24B-v2 --label 24B

# 54L b2_12：54 层，717 张量，5,143,730,240 B
python gguf_prune.py Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Bonsai\Ternary-Bonsai-2.5-54L-b2_12-PTQ1_0.gguf --drop 9,10,15,16,17,28,29,30,31,32 --name Ternary-Bonsai-2.5-54L-b2_12 --label 23B
```

字节数的可预测性值得记一条：文件大小只由**删掉的 linear / full 层各几块**决定，删层位置无关。v1 与 v2 都删 6 SSM + 2 full，产物字节数完全相同（5,315,520,288 B），sha256 却不同——所以核对身份只能靠 sha256，不能靠 size。

---

## 2. 评测语料重建（parquet → `wiki.test.raw`）

原 `wiki.test.raw` 曾丢失，从 HF 的 parquet 重建，得到 1,292,013 B / 4,358 行（官方 1,290,590 B，不完全逐字节一致，所以这套口径的 PPL 不能和早期报告混用）。

```powershell
$u = 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet'
Invoke-WebRequest -Uri $u -OutFile "$root\data\corpora\wikitext-test.parquet" -UseBasicParsing
```

```python
import pyarrow.parquet as pq

t = pq.read_table(r"C:\Users\Administrator\Documents\Bonsai 2.5 PTQ_1 ITEM\data\corpora\wikitext-test.parquet")
lines = t.column("text").to_pylist()
txt = "\n".join(lines)
open(r"C:\Users\Administrator\Documents\Bonsai 2.5 PTQ_1 ITEM\data\corpora\wiki.test.raw", "w", encoding="utf-8", newline="\n").write(txt)
print("rows", len(lines), "bytes", len(txt.encode()))
```

自助语料（HellaSwag，7,770,677 B / 10,042 题）：

```powershell
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt' `
  -OutFile "$root\data\corpora\hellaswag_val_full.txt" -UseBasicParsing
```

---

## 3. MMLU 500（现行口径：parquet + `/completion` logprobs）

**旧口径已作废。** 早先用 `llama-perplexity --multiple-choice` + 自建二进制题库（`mmlu500_mc.bin`，287,596 B）。问题在读取端：Windows 文本模式下 0x1A / CRLF 会把题库截断，同一文件在不同机器上被读成不同题数，旧的 MMLU 绝对值一律不能引用（见报告 §23）。二进制题库与那段构建代码已随作废一并删除，不再保留。

现行做法不落任何二进制资产：直接读 parquet，把每题四个选项写成 `A. / B. / C. / D.` 的 prompt，走 `/completion` 取 `n_probs=20`，用 `exp(logprob)` 比较四个单字母 token 的概率，取最大者。与 `--multiple-choice` 的长度归一化似然在本 tokenizer 上等价，因为字母恒为单 token。

```powershell
# 起服务（每题一次前向，不生成）
& 'D:\llama-prism\build\bin\Release\llama-server.exe' `
  -m 'D:\llama-prism\Bonsai\Ternary-Bonsai-2.5-24B-PTQ1_0.gguf' --alias v1 `
  -c 4096 -np 1 -ngl 99 -fa on -t 6 --jinja `
  --chat-template-file 'D:\llama-prism\jinja\cot_off.jinja' `
  --api-key sk-bonsai-local --port 8080

# 打分（500 题约 200 s）
python "$root\scripts\mmlu_score.py" --base http://127.0.0.1:8080 --key sk-bonsai-local `
  --data "$root\data\mmlu\mmlu_all_test.parquet" --n 500 --label v1 `
  --out "$root\data\mmlu\mmlu_v1.json"
```

题目固定：`random.Random(42)` 洗牌后取前 500（14,042 → 500）。换 `--n` 就不是同一批题，与历史数字不可比。

**题目分类**（`data\mmlu\mmlu_subjects.csv`）：57 个学科，三列 `items_total` / `items_in_500` / `share_of_500_pct`，由 `scripts\mmlu_subjects.py` 从 parquet 直接生成。500 题覆盖全部 57 个学科，但每科题数极不均：最少 1 题（astronomy / international_law / college_computer_science 等），最多 49 题（professional_law），均值 8.8。所以**学科级准确率在本题集上没有分辨率**——1 题的学科只有 0 % 或 100 %。报告里只用它列"最差学科"做定性线索，不做学科间比较。

```powershell
python "$root\scripts\mmlu_subjects.py"
# 57 subjects, 14042 items -> ...\data\mmlu\mmlu_subjects.csv
```

判分细节：`/completion` 只返回 `logprob` 不返回 `prob`，脚本统一 `exp(logprob)`；top-20 里找不到字母的题记 `missing`，本轮 14 个检查点均为 0。

---

## 4. 统计脚本（CI / 配对检验 / 未配对 z）

日志格式：`llama-perplexity` 的 HellaSwag 输出 `行号 \t 百分比% \t [CI]`，MMLU 输出 `行号 \t 百分比`。两者都是**累计**正确率，可以反解出逐题对错，前提是有完整 400/500 行。

```python
import re, math, os

def parse_per_task(path, total):
    """从累计正确率反解每题对错（1/0）"""
    rows = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^\s*(\d+)\s+([0-9.]+)%?", line.strip())
        if m:
            rows[int(m.group(1))] = float(m.group(2))
    if total not in rows:
        return None
    corr, prev_c = [], 0
    for i in range(1, total + 1):
        if i not in rows:
            continue
        c = int(round(rows[i] * i / 100.0))
        corr.append(1 if c > prev_c else 0)
        prev_c = c
    return corr

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d * 100, (c + h) / d * 100

def mcnemar(a, b):
    """a/b 为逐题 0/1 列表，返回 一致率、a独对、b独对、chi2、p"""
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    agree = sum(1 for x, y in zip(a, b) if x == y) / len(a) * 100
    nd = n10 + n01
    if nd == 0:
        return agree, n10, n01, 0.0, 1.0
    chi = (abs(n10 - n01) - 1) ** 2 / nd
    p = math.erfc(math.sqrt(chi / 2))
    return agree, n10, n01, chi, p

def unpaired_z(k1, n1, k2, n2):
    """没有逐题数据时的两比例检验（比配对检验保守约一倍 SE）"""
    p1, p2 = k1 / n1, k2 / n2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = (p1 - p2) / se if se else 0.0
    return p1 - p2, se, z, math.erfc(abs(z) / math.sqrt(2))

# 示例
k, n = 269, 400
print("wilson", wilson(k, n))
```

配对检验比未配对敏感约 2–4 倍：同是 4.75 pp 的差，配对 SE 1.20 pp（≈4σ），未配对 SE 约 3.26 pp（≈1.1σ）。**同题同序的两个模型一定要做配对**，否则会把确定的差异测成不显著。

---

## 5. 评测批处理脚本

### 5.1 单个模型的五项（PPL 512 / PPL 2048 / KLD / HellaSwag / MMLU）

KLD 是两段式：教师先用 `--save-all-logits` 落盘一次（同语料、同 `-c`、同 `--chunks`），之后所有学生复用同一个 bin，不必重跑教师。

```powershell
$exe = 'D:\llama-prism\build\bin\Release\llama-perplexity.exe'
$m   = 'D:\llama-prism\Bonsai\Ternary-Bonsai-2.5-24B-PTQ1_0.gguf'
$dir = 'D:\llama-prism\Bonsai'
$cor = "$root\data\corpora"
$log = "$dir\kld"

# 0) 教师 log-prob（只需一次）
& $exe -m "$dir\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" -f "$cor\wiki.test.raw" -c 512 --chunks 8 `
  -ngl 99 -fa on -t 6 --save-all-logits "$log\teacher27b_c512x8.bin"

# 1) PPL
& $exe -m $m -f "$cor\wiki.test.raw" -c 512  --chunks 8 -ngl 99 -fa on -t 6 1> "$log\p512.out" 2> "$log\p512.err"
& $exe -m $m -f "$cor\wiki.test.raw" -c 2048 --chunks 4 -ngl 99 -fa on -t 6 1> "$log\p2048.out" 2> "$log\p2048.err"

# 2) KLD + top-1 一致率
& $exe -m $m -f "$cor\wiki.test.raw" -c 512 --chunks 8 -ngl 99 -fa on -t 6 `
  --kl-divergence --kl-divergence-base "$log\teacher27b_c512x8.bin" 1> "$log\kld.out" 2> "$log\kld.err"

# 3) HellaSwag（种子在源码里写死，同批必然同题；1204 = 全集）
& $exe -m $m -f "$cor\hellaswag_val_full.txt" --hellaswag --hellaswag-tasks 1204 `
  -c 1024 -ngl 99 -fa on -t 6 1> "$log\hs.out" 2> "$log\hs.err"

# 4) MMLU 500 —— 现行口径走 llama-server，见 §3
python "$root\scripts\mmlu_score.py" --base http://127.0.0.1:8080 --key sk-bonsai-local `
  --data "$root\data\mmlu\mmlu_all_test.parquet" --n 500 --label v1 `
  --out "$root\data\mmlu\mmlu_v1.json"
```

时长参考（RTX 4060 Laptop 8 GB）：PPL512 约 20 s、PPL2048 约 35 s、KLD 约 20 s、HellaSwag 1204 约 300 s、MMLU 500 约 200 s（走 llama-server，逐题一次前向）。

### 5.2 整批脱离前台运行

```powershell
Start-Process -FilePath 'pwsh' `
  -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File','D:\llama-prism\_run_all.ps1') `
  -WorkingDirectory 'D:\llama-prism' -WindowStyle Hidden
```

脚本内部每步往 `kld\done.txt` 追加一行 `任务 exit=... elapsed=...s`，轮询这个文件即可判断进度。

### 5.3 吞吐

```powershell
& 'D:\llama-prism\build\bin\Release\llama-bench.exe' `
  -m 'D:\llama-prism\Bonsai\A.gguf' -m 'D:\llama-prism\Bonsai\B.gguf' `
  -p 512 -n 128 -ngl 99 -fa 1 -r 3
```

两个文件要比大小，必须**在同一次调用里背靠背跑**——跨会话的绝对值会差 30 % 以上（热状态不同）。多模型技巧：`-m` 写多次，**不要**把 PowerShell 数组塞给单个 `-m`（会展开成 `'A' 'B'` 两个参数，报 `failed to open GGUF file ''...''`）。

### 5.4 一整批六项跑完的脚本（本轮实际使用，可整段改文件名复用）

把 `$m` 换掉就是任意候选档的整套评测。每步往 `b2_12_done.txt` 追加一行，轮询行数即知进度（5 行 = 只剩 bench）。

```powershell
$ErrorActionPreference = 'Continue'
$exe = 'D:\llama-prism\build\bin\Release\llama-perplexity.exe'
$bench = 'D:\llama-prism\build\bin\Release\llama-bench.exe'
$dir = 'D:\llama-prism\Bonsai'
$log = Join-Path $dir 'kld'
$m   = Join-Path $dir 'Ternary-Bonsai-2.5-54L-b2_12-PTQ1_0.gguf'
$cor = Join-Path $root 'data\corpora\wiki.test.raw'
$done = Join-Path $log 'b2_12_done.txt'
Remove-Item $done -ErrorAction SilentlyContinue

$sw = [Diagnostics.Stopwatch]::StartNew()
& $exe -m $m -f $cor -c 512 --chunks 8 -ngl 99 -fa on -t 6 1> (Join-Path $log 'b2_12_512.out') 2> (Join-Path $log 'b2_12_512.err')
"ppl512 exit=$LASTEXITCODE elapsed=$([int]$sw.Elapsed.TotalSeconds)s" | Add-Content $done

$sw.Restart()
& $exe -m $m -f $cor -c 2048 --chunks 4 -ngl 99 -fa on -t 6 1> (Join-Path $log 'b2_12_2048.out') 2> (Join-Path $log 'b2_12_2048.err')
"ppl2048 exit=$LASTEXITCODE elapsed=$([int]$sw.Elapsed.TotalSeconds)s" | Add-Content $done

$sw.Restart()
& $exe -m $m -f $cor -c 512 --chunks 8 -ngl 99 -fa on -t 6 --kl-divergence --kl-divergence-base (Join-Path $log 'teacher27b_c512x8.bin') 1> (Join-Path $log 'b2_12_kld.out') 2> (Join-Path $log 'b2_12_kld.err')
"kld exit=$LASTEXITCODE elapsed=$([int]$sw.Elapsed.TotalSeconds)s" | Add-Content $done

$sw.Restart()
& $exe -m $m -f (Join-Path $root 'data\corpora\hellaswag_val_full.txt') --hellaswag --hellaswag-tasks 1204 -c 1024 -ngl 99 -fa on -t 6 1> (Join-Path $log 'hs_b2_12.out') 2> (Join-Path $log 'hs_b2_12.err')
"hellaswag exit=$LASTEXITCODE elapsed=$([int]$sw.Elapsed.TotalSeconds)s" | Add-Content $done

# MMLU 走 llama-server，不在这一批里；单独起服务后跑 §3 的命令

$sw.Restart()
& $bench -m $m -m (Join-Path $dir 'Ternary-Bonsai-2.5-24B-PTQ1_0.gguf') -p 512 -n 128 -ngl 99 -fa 1 -r 3 1> (Join-Path $log 'bench_b2_12.out') 2> (Join-Path $log 'bench_b2_12.err')
"bench exit=$LASTEXITCODE elapsed=$([int]$sw.Elapsed.TotalSeconds)s" | Add-Content $done
```

脱离前台：

```powershell
Start-Process -FilePath 'pwsh' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File','D:\llama-prism\_run_b2_12.ps1') -WorkingDirectory 'D:\llama-prism' -WindowStyle Hidden
```

实测耗时（54L，同样 4060 Laptop）：`ppl512 20s / ppl2048 24s / kld 15s / hellaswag 286s / bench 46s`，这一批约 6.5 分钟；MMLU 500 另计约 186 s。层数少 → KLD 比 56 层快，HellaSwag 反而与 56 层持平（批大小固定，跟层数线性相关的那部分被评估框架开销盖住）。

### 5.5 结果怎么取

| 指标 | 取法 |
| :--- | :--- |
| PPL | `.out` 最后一行形如 `[1]7.47,[2]10.47,...`，**末项即总 PPL**；不要拿均值 |
| KLD / top-1 | `grep 'Mean    KLD'` 与 `'Same top p'` 两行 |
| HellaSwag | 末行形如 `1204  70.43000000%  [67.83%, 72.94%]`；第二列是准确率，自带 Wilson 区间 |
| MMLU | 不看日志，直接读 `data\mmlu\mmlu_<label>.json` 的 `correct` / `acc`，逐题在 `rows[]` 里（含 `ok` 与四项概率），配对检验直接用它 |
| 计数 | `round(acc% × n / 100)` 可反推题数；MMLU 另看 `missing` 字段（应为 0） |
| 吞吐 | `bench_*.out` 里按行 `size` 列区分模型（同一批里 GiB 不同） |

---

## 6. `llama-perplexity` 的 `-f` 二进制补丁

问题：`-f` 走 `std::ifstream` 文本模式，Windows 下遇 `0x1A` 当 EOF、`CRLF` 折成 `LF`，MMLU 二进制题库直接读坏（报 `failed to read task positions from prompt`）。

补丁（`D:\llama-prism\common\arg.cpp`）：新增一个二进制读取函数，**只**在 `-f` 路径启用，其余 `read_file` 调用（如 `--chat-template-file`）行为不变。

```cpp
static std::string read_file_binary(const std::string & fname) {
    std::ifstream file(fname, std::ios::binary);
    if (!file) {
        throw std::runtime_error(string_format("error: failed to open file '%s'\n", fname.c_str()));
    }
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();
    return content;
}
```

```cpp
// {"-f", "--file"} 的 lambda 里
params.prompt = read_file_binary(value);   // 原来是 read_file(value)
```

重编（只编这一个目标，`llama-server` 不受影响）：

```powershell
Copy-Item 'D:\llama-prism\build\bin\Release\llama-perplexity.exe' 'D:\llama-prism\build\bin\Release\llama-perplexity.exe.bak'
cmake --build D:\llama-prism\build --config Release --target llama-perplexity -- /m /v:m
```

**这条补丁就是 MMLU 绝对值作废的根因记录**：同一个 `.bin` 在打了补丁与没打补丁的机器上被读成不同题数，于是"60.60 %"这类数字无法跨机器复现。补丁本身能修好读取，但已经跑过的旧结果无法回填，v5.0 起 MMLU 直接换到 `/completion`（§3），不再走 `-f`、不再落二进制题库。补丁保留只对纯文本语料有意义——`wiki.test.raw` 与 `hellaswag_val_full.txt` 都是 LF、不含 `0x1A`，加不加结果一致。

---

## 7. 生成侧抽查（模型是否真的能用）

```powershell
$cli = 'D:\llama-prism\build\bin\Release\llama-cli.exe'
cmd /c "`"$cli`" -m D:\llama-prism\Bonsai\X.gguf -ngl 99 -fa on -c 2048 -n 48 --temp 0 -p `"The capital of France is`" --no-display-prompt < NUL"
```

两个坑：`llama-cli` 不认 `-no-cnv`（旧语法），非交互必须靠 `< NUL` 关掉 stdin；`chcp 65001` 放在脚本里会 flush 掉重定向的 stdin，导致 `set /p` 读空。

---

## 8. `lora_prune.py` —— 把 LoRA 重映射到剪枝后的层表

v5.0 补上了上一版缺失的这一环。适配器按块存储（`blk.N.<proj>.weight.lora_{a,b}`），所以剪枝后要改的只有块号：存活块按 `gguf_prune.py` 的同一套规则重编号，被删块的两个站点丢弃，张量字节原样复制。

```powershell
# n2（Terse）
python "$root\scripts\lora_prune.py" 'D:\Download\Ternary-Bonsai-2.5-27B-Uncensored-LoRA.gguf' `
  'D:\llama-prism\Bonsai\Ternary-Bonsai-2.5-24B-Terse-Uncensored-LoRA.gguf' `
  --drop 9,10,15,16,17,28,31,46 --name 'Ternary-Bonsai-2.5-24B-Terse-Uncensored-LoRA' `
  --base 'Ternary-Bonsai-2.5-24B-Terse-PTQ1_0.gguf' --sha aa1ac7a0...

# m1p（Flat）
python "$root\scripts\lora_prune.py" 'D:\Download\Ternary-Bonsai-2.5-27B-Uncensored-LoRA.gguf' `
  'D:\llama-prism\Bonsai\Ternary-Bonsai-2.5-24B-Flat-Uncensored-LoRA.gguf' `
  --drop 9,10,15,16,17,31,45,46 --name 'Ternary-Bonsai-2.5-24B-Flat-Uncensored-LoRA' `
  --base 'Ternary-Bonsai-2.5-24B-Flat-PTQ1_0.gguf' --sha e6da2b8f...
```

写进适配器的元数据：`general.name`、`prism.abliterate.base_gguf`、`base_sha256`、`sites`（站点数）。其余 KV（方向文件、sha、row、basis、target_layers）原样继承。

**验证方法（可复用）**：用 `--drop 9,10,15,16,17,28,29,31` 从同一个 27B 适配器重建 v1 的 LoRA，与已发布文件逐张量比对——224 个张量名与字节全等、14 个 KV 全等，仅 KV 排布顺序不同（所以文件 sha 不同、内容相同）。这条重建是 n2 / m1p 两份产物的正确性依据。

```powershell
$env:PYTHONPATH='D:\llama-prism\gguf-py'
python "$root\scripts\lora_cmp.py" '<已发布 v1 LoRA>' '<重建的 v1 LoRA>'
python "$root\scripts\lora_validate.py"   # 三个模型：块数、attn_output↔full、ssm_out↔linear、sites
```

`lora_validate.py` 的三条断言（全部通过，均 112 站点 / 224 张量）：

- 适配器块数 = 检查点 `block_count`（56）；
- 带 `attn_output` 的块集合 = `recurrent_layers` 里为 0 的块（14 个）；
- 带 `ssm_out` 的块集合 = 为 1 的块（42 个），`ffn_down` 覆盖全部 56 块。

**强度**：站点数等比衰减，等效上游 1.25 的强度是 `1.25 × 128 / 站点数`；112 站点 → 1.43（三个版本同值）。CLI 语法 `--lora-scaled "FILE:SCALE"`，**路径必须相对**（盘符冒号会破坏 `FNAME:SCALE` 解析），工作目录设在模型目录。

---

## 9. 复现清单（从零到一套数）

```text
1) 环境：$env:PYTHONPATH='D:\llama-prism\gguf-py'；确认 build\bin\Release 下的 exe 可用；
   $root 指向项目根（数据与脚本都在里面）
2) 语料：§2 重建 data\corpora\wiki.test.raw（1,292,013 B）+ 下载 hellaswag_val_full.txt
3) 题目：直接读 data\mmlu\mmlu_all_test.parquet（14,042 题，种子 42 取前 500）；
   学科分类 = scripts\mmlu_subjects.py → mmlu_subjects.csv
4) 教师：llama-perplexity --save-all-logits → teacher27b_c512x8.bin（约 1.0 GB）
5) 剪枝：§1 对每个候选清单跑 gguf_prune.py，记录 sha256 与张量数
6) LoRA：§8 用 lora_prune.py 按同一层表重映射，lora_validate.py 校验三条断言
7) 验收：llama-cli 单轮生成 → §5.4 整批（PPL 512/2048 → KLD → HellaSwag → bench）
        → §3 起服务跑 MMLU 500 → §5.5 取数
8) 统计：§4 出 Wilson CI、配对 McNemar、未配对 z；同题同序优先配对
9) RP 与停走：rpbench\rpbench.py（RP_PENALTY 环境变量）→ pathprobe\analyze_stop3.py、
   analyze_ingen.py、sharp_sum.py 复核 §27 / §28
```

单档全流程实测预算：构建 20 s + 六项约 9.6 分钟（54L），56 层约 10.5 分钟，52 层约 11 分钟——一轮完整对照（教师 + 三个候选）不到一小时。

## 10. 归档说明

- **数据**：`data\` 下按来源分目录。`data\probes\voided\` 是两版作废的停走探针数据，**禁止引用**（目录内有 README 说明作废原因）。
- **脚本**：`scripts\` 下按用途分子目录；`scripts\voided\` 是作废方法对应的脚本，只为解释 voided 数据保留；`scripts\_tools\` 是文档加工用的一次性小工具。
- **未清理的大件**：`D:\llama-prism\Bonsai\` 保留教师 27B、三个发布版、三份 LoRA、54L b2_12（§27 的 54 层对照点）与 Bonsai 2 的 2B/4B/9B 旧档。
- **已清理**：`Bonsai\test\` 下 6 个失败候选（n1、n4、c1、c3 为独立副本，n2/m1p 为已发布文件的硬链接），共 29.7 GB 逻辑体积；22B 本体在更早一轮已删除，只剩孤儿 LoRA。
