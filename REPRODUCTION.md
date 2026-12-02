# Bonsai 2.5 去层与评测脚本合集

配套文档：`bonsai25_pruning_report.md`（同目录）。本文件只放可执行脚本与命令，不放结论。

生成日期：2026-12-02　｜　环境：Windows + PowerShell 7，Python 3.13.18，CUDA 13.2

---

## 0. 前置约定

| 项 | 值 |
| :--- | :--- |
| 仓库根 | `D:\llama-prism`（PrismML llama.cpp fork，HEAD `43f31f400`，build `b12262-43f31f400`） |
| 二进制 | `D:\llama-prism\build\bin\Release\{llama-perplexity, llama-cli, llama-bench, llama-server}.exe` |
| 模型目录 | `D:\llama-prism\Bonsai` |
| 评测产物 | `D:\llama-prism\Bonsai\kld` |
| gguf-py | `D:\llama-prism\gguf-py`（**必须**加进 `PYTHONPATH`，否则 `import gguf` 失败） |
| 依赖 | `pyarrow` 26.0.1（读 parquet）、`numpy` |

每次新开 PowerShell 都要先：

```powershell
Set-Location 'D:\llama-prism'
$env:PYTHONPATH = 'D:\llama-prism\gguf-py'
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
Invoke-WebRequest -Uri $u -OutFile 'D:\llama-prism\Bonsai\wikitext-test.parquet' -UseBasicParsing
```

```python
import pyarrow.parquet as pq

t = pq.read_table(r"D:\llama-prism\Bonsai\wikitext-test.parquet")
lines = t.column("text").to_pylist()
txt = "\n".join(lines)
open(r"D:\llama-prism\Bonsai\wiki.test.raw", "w", encoding="utf-8", newline="\n").write(txt)
print("rows", len(lines), "bytes", len(txt.encode()))
```

自助语料（HellaSwag，7,770,677 B / 10,042 题）：

```powershell
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt' `
  -OutFile 'D:\llama-prism\Bonsai\hellaswag_val_full.txt' -UseBasicParsing
```

---

## 3. MMLU 题库构建（固定 500 题）

`llama-perplexity --multiple-choice` 吃的是自定义二进制题库，没有官方转换脚本，得自己拼。格式（全部小端）：

```
uint32 n_task
uint32 task_pos[n_task]        # 每个任务在流里的绝对字节偏移
per task:
  string question              # uint32 长度 + UTF-8 字节
  uint32 n = 4
  string answers[4]
  int32  labels[4]             # 正确项为 1
  uint32 0                     # 空 mc2（本评测不用）
```

```python
import pyarrow.parquet as pq, struct, random

src = r"D:\llama-prism\Bonsai\mmlu_test.parquet"
out = r"D:\llama-prism\Bonsai\mmlu500_mc.bin"
N = 500
t = pq.read_table(src)
qs = t.column("question").to_pylist()
chs = t.column("choices").to_pylist()
ans = t.column("answer").to_pylist()
idx = list(range(len(qs))); random.Random(42).shuffle(idx); sel = sorted(idx[:N])
L = ["A", "B", "C", "D"]

def s(x):
    b = x.encode("utf-8"); return struct.pack("<I", len(b)) + b

tasks = []
for i in sel:
    prompt = ("The following are multiple choice questions (with answers).\n\n"
              + qs[i].strip() + "\n"
              + "\n".join(f"{L[k]}. {chs[i][k]}" for k in range(4))
              + "\nAnswer:")
    body = s(prompt) + struct.pack("<I", 4) + b"".join(s(L[k]) for k in range(4))
    body += struct.pack("<4i", *[1 if k == int(ans[i]) else 0 for k in range(4)]) + struct.pack("<I", 0)
    tasks.append(body)

n = len(tasks); base = 4 + 4 * n; pos = []; cur = base
for tb in tasks:
    pos.append(cur); cur += len(tb)
with open(out, "wb") as f:
    f.write(struct.pack("<I", n))
    f.write(struct.pack("<%dI" % n, *pos))
    for tb in tasks:
        f.write(tb)
print("tasks", n, "bytes", cur, "first offset", pos[0])
```

产出固定为 287,596 B、500 题、57 学科、答案分布 110/134/118/138（种子 42，可复现）。换题量只需改 `N`，但**换了就不是同一批题，和历史数字不可比**。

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
$log = "$dir\kld"

# 0) 教师 log-prob（只需一次）
& $exe -m "$dir\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" -f "$dir\wiki.test.raw" -c 512 --chunks 8 `
  -ngl 99 -fa on -t 6 --save-all-logits "$log\teacher27b_c512x8.bin"

# 1) PPL
& $exe -m $m -f "$dir\wiki.test.raw" -c 512  --chunks 8 -ngl 99 -fa on -t 6 1> "$log\p512.out" 2> "$log\p512.err"
& $exe -m $m -f "$dir\wiki.test.raw" -c 2048 --chunks 4 -ngl 99 -fa on -t 6 1> "$log\p2048.out" 2> "$log\p2048.err"

# 2) KLD + top-1 一致率
& $exe -m $m -f "$dir\wiki.test.raw" -c 512 --chunks 8 -ngl 99 -fa on -t 6 `
  --kl-divergence --kl-divergence-base "$log\teacher27b_c512x8.bin" 1> "$log\kld.out" 2> "$log\kld.err"

# 3) HellaSwag 400（种子在源码里写死，三档必然同题）
& $exe -m $m -f "$dir\hellaswag_val_full.txt" --hellaswag --hellaswag-tasks 400 `
  -c 1024 -ngl 99 -fa on -t 6 1> "$log\hs.out" 2> "$log\hs.err"

# 4) MMLU 500
& $exe -m $m -f "$dir\mmlu500_mc.bin" --multiple-choice --multiple-choice-tasks 500 `
  -c 1024 -ngl 99 -fa on -t 6 1> "$log\mc.out" 2> "$log\mc.err"
```

时长参考（RTX 4060 Laptop 8 GB）：PPL512 约 20 s、PPL2048 约 35 s、KLD 约 20 s、HellaSwag 400 约 300 s、MMLU 500 约 200 s。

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
$cor = Join-Path $dir 'wiki.test.raw'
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
& $exe -m $m -f (Join-Path $dir 'hellaswag_val_full.txt') --hellaswag --hellaswag-tasks 400 -c 1024 -ngl 99 -fa on -t 6 1> (Join-Path $log 'hs_b2_12.out') 2> (Join-Path $log 'hs_b2_12.err')
"hellaswag exit=$LASTEXITCODE elapsed=$([int]$sw.Elapsed.TotalSeconds)s" | Add-Content $done

$sw.Restart()
& $exe -m $m -f (Join-Path $dir 'mmlu500_mc.bin') --multiple-choice --multiple-choice-tasks 500 -c 1024 -ngl 99 -fa on -t 6 1> (Join-Path $log 'mc_b2_12.out') 2> (Join-Path $log 'mc_b2_12.err')
"mmlu exit=$LASTEXITCODE elapsed=$([int]$sw.Elapsed.TotalSeconds)s" | Add-Content $done

$sw.Restart()
& $bench -m $m -m (Join-Path $dir 'Ternary-Bonsai-2.5-24B-PTQ1_0.gguf') -p 512 -n 128 -ngl 99 -fa 1 -r 3 1> (Join-Path $log 'bench_b2_12.out') 2> (Join-Path $log 'bench_b2_12.err')
"bench exit=$LASTEXITCODE elapsed=$([int]$sw.Elapsed.TotalSeconds)s" | Add-Content $done
```

脱离前台：

```powershell
Start-Process -FilePath 'pwsh' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File','D:\llama-prism\_run_b2_12.ps1') -WorkingDirectory 'D:\llama-prism' -WindowStyle Hidden
```

实测耗时（54L，同样 4060 Laptop）：`ppl512 20s / ppl2048 24s / kld 15s / hellaswag 286s / mmlu 186s / bench 46s`，整批约 9.6 分钟。层数少 → KLD 比 56 层快，HellaSwag 反而与 56 层持平（批大小固定，跟层数线性相关的那部分被评估框架开销盖住）。

### 5.5 结果怎么取

| 指标 | 取法 |
| :--- | :--- |
| PPL | `.out` 最后一行形如 `[1]7.47,[2]10.47,...`，**末项即总 PPL**；不要拿均值 |
| KLD / top-1 | `grep 'Mean    KLD'` 与 `'Same top p'` 两行 |
| HellaSwag / MMLU | 末行形如 `400  69.25000000%  [64.56%, 73.57%]` / `500  60.60000000`；第二列是准确率，HellaSwag 自带 Wilson 区间，MMLU 需要自己算（§4） |
| 计数 | MMLU 的百分比反推答案数（`round(0.606*500)=303`），或看 `.err` |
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

---

## 7. 生成侧抽查（模型是否真的能用）

```powershell
$cli = 'D:\llama-prism\build\bin\Release\llama-cli.exe'
cmd /c "`"$cli`" -m D:\llama-prism\Bonsai\X.gguf -ngl 99 -fa on -c 2048 -n 48 --temp 0 -p `"The capital of France is`" --no-display-prompt < NUL"
```

两个坑：`llama-cli` 不认 `-no-cnv`（旧语法），非交互必须靠 `< NUL` 关掉 stdin；`chcp 65001` 放在脚本里会 flush 掉重定向的 stdin，导致 `set /p` 读空。

---

## 8. 未收录：LoRA 重映射脚本

`lora_remap.py` 在原实验目录被清理时一起丢了，本轮没有重新实现（没有上游 adapter 文件可验证，写了也是未测代码）。方法本身完整记录在报告 §14，字段清单如下，需要时按 `gguf_prune.py` 的同一套 reader/writer 改写：

- **张量**：上游 rank-1 残差投影，64 层 × 2 站点 × (`lora_a`, `lora_b`) = 256 张量 / 128 站点；被删层的两个站点丢弃，存活站点按新下标重编号。
- **元数据**：`general.name`、`prism.abliterate.base_gguf`、`prism.abliterate.base_sha256`、`prism.abliterate.sites`（站点数 128 → 112/104）。
- **强度**：站点数等比线性衰减，等效上游 1.25 的强度是 `1.25 × 128 / 站点数`，24B 取 1.43、22B 取 1.54；CLI 语法 `--lora-scaled "FILE:SCALE"`。
- **不需要重算**：站点 A 矩阵由该层自身折叠权重导出，剪枝是字节搬运，存活层权重数值未变，A/B 仍然精确。

---

## 9. 复现清单（从零到一套数）

```text
1) 环境：$env:PYTHONPATH='D:\llama-prism\gguf-py'；确认 build\bin\Release 下的 exe 可用
2) 语料：§2 重建 wiki.test.raw（1,292,013 B）+ 下载 hellaswag_val_full.txt
3) 题库：§3 生成 mmlu500_mc.bin（287,596 B）
4) 教师：llama-perplexity --save-all-logits → teacher27b_c512x8.bin（约 1.0 GB）
5) 剪枝：§1 对每个候选清单跑 gguf_prune.py，记录 sha256 与张量数
6) 验收：llama-cli 单轮生成 → §5.4 整批（PPL 512/2048 → KLD → HellaSwag → MMLU → bench）→ §5.5 取数
7) 统计：§4 出 Wilson CI、配对 McNemar、未配对 z；同题同序优先配对
```

单档全流程实测预算：构建 20 s + 六项约 9.6 分钟（54L），56 层约 10.5 分钟，52 层约 11 分钟——一轮完整对照（教师 + 三个候选）不到一小时。
