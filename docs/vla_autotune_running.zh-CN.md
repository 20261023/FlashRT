# 在你自己的机器上运行 VLA autotune

本文说明如何在**任意**单 GPU 环境里跑完一轮 autotune。它不假设你有 Slurm、
不假设你用某个超算中心，也不假设你和作者用同一张卡。

需要的只有三样：一张能跑目标模型的 GPU、一个装好依赖的 Python 环境、模型权重。

## 1. 先确认你的环境属于哪一类

| 你的环境 | 怎么跑 | 看哪一节 |
|---|---|---|
| 本地一张 GPU，直接能用 | 直接运行 | §3 |
| 远程一台机器，SSH 进去就能用卡 | 直接运行 | §3 |
| 调度系统（Slurm、PBS、LSF、K8s） | 把命令包进作业脚本 | §4 |
| 多张卡 | 本项目只用单卡，固定到一张即可 | §3 |

无论哪一类，**测量必须在真正拿到 GPU 的进程里执行**。在没有卡的机器上（例如集群的登录节点）能 import 成功不代表能测量，这类结果一律不作为证据。

## 2. 环境要求

| 项 | 要求 | 说明 |
|---|---|---|
| Python | ≥ 3.10 | 开发用的是 3.11 |
| PyTorch | ≥ 2.7 | `torch.compile` 路径建议 2.11 |
| GPU | 单卡，显存按模型定 | 下表给出已验证的档位 |
| 权重 | 本地目录 | 不在测量过程中联网下载 |

各模型已验证的硬件与显存下限：

| 模型 | 已验证 | 架构要求 |
|---|---|---|
| π0 / π0.5 | A800 80GB | SM80 及以上 |
| Hy-Embodied-0.5-VLA | A800 80GB | SM80 及以上 |
| DM0.5 | A800 80GB | SM80 及以上 |
| FastWAM | A800 80GB | SM80 及以上 |
| SmolVLA | A800 80GB | SM80 及以上 |

**只在 A800（SM80）上验证过。**换卡要重测基线，不能沿用本仓库的数字——
不同架构、不同 Torch 版本、不同 attention 后端都会改变延迟和数值。

FP8 和 NVFP4 的路径需要 SM89/SM90/SM100 及以上，**A800 不支持**，所以本项目没有这两条路线的结果。你的卡若支持，需要自己重跑质量门，不能假定通过。

## 3. 直接运行（无调度系统）

### 3.1 准备环境变量

把下面这段存成你自己的 `env.sh`，按注释改路径：

```bash
#!/usr/bin/env bash
# 项目工作根：放结果、日志、快照、缓存
export AT=/path/to/your/autotune-root
# 仓库位置
export REPO=/path/to/FlashRT

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1

# 测量期间不联网取权重
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 把缓存收进项目内，避免污染全局
export XDG_CACHE_HOME="$AT/cache/xdg" HF_HOME="$AT/cache/hf"
export TORCH_HOME="$AT/cache/torch" TORCH_EXTENSIONS_DIR="$AT/cache/torch_ext"
export TMPDIR="$AT/tmp"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TMPDIR"

# 固定到一张卡
export CUDA_VISIBLE_DEVICES=0
```

线程数建议也固定下来，否则不同机器的 CPU 核数会让 host 侧耗时不可比：

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
```

### 3.2 跑一轮

```bash
source env.sh
python -B -u -m flash_rt.vla.autotune.batch --plan "$AT/campaigns/r0/plan.json"
```

一个 plan 里串行跑 reference → candidate → bookend，详见
[autotune 流程](vla_autotune_pipeline.zh-CN.md)。

## 4. 有调度系统时

把 §3.2 那两行包进你站点的作业脚本即可。本项目对调度器**没有**特殊要求，但有四条和测量可信度相关的约定：

1. **一个 campaign 用一个 allocation。**reference、candidate、bookend 必须在同一次分配、同一张卡上串行执行，否则首尾漂移无法解释。
2. **让作业跑到自然终态。**不设模型级 timeout、不中途取消、不重复提交同一个作业。排队时间不计入任何成本或停止条件。
3. **CPU 和内存交给站点默认配比。**手工指定核数、绑核容易和站点配置冲突，也让不同站点的结果不可比。
4. **优先用批处理提交，不用交互式分配。**交互式分配通常申请到就计费、程序结束不自动释放。

Slurm 的最小例子（其他调度器同理，换成对应语法）：

```bash
#!/bin/bash
#SBATCH --gpus=1
source /path/to/env.sh
python -B -u -m flash_rt.vla.autotune.batch --plan "$AT/campaigns/r0/plan.json"
```

分区名、队列名、账号、模块加载方式各站点都不同，**本仓库不提供这些值**。把它们写进你自己的 `env.sh` 和作业脚本，不要提交到仓库。

## 5. 换环境之后必须重做的事

本仓库发布的延迟数字只在原始测量环境内成立。你换了卡、Torch 版本、attention 后端或预处理，以下三件事都要重做：

1. **重测基线。**用你的环境跑一次默认配置，作为你自己的参考点。
2. **重跑质量门。**两道门（对项目基线、对作者实现）都要在你的环境里重新通过；本仓库的"通过"不迁移。
3. **重做分游 profile。**瓶颈分布随硬件变化，别的卡上的瓶颈不是你的瓶颈。

跳过这三步直接引用本仓库的数字，结论不成立。

## 6. 报告数字时的口径

一条结果要同时说明四件事，缺一不可：

- **硬件与软件**：卡型号、Torch 版本、attention 后端。
- **稳态还是含准备时间**：模型加载、编译、graph capture、warmup 默认都不计入稳态中位数。若路径需要编译（例如 FastWAM 的 compiled 路径冷编译约 24.6 秒），要同时给出冷启动数字。
- **比较对象**：是对作者实现、对项目自身基线，还是对另一个候选。"整套实现对整套实现"的比值不能说成单个 kernel 的加速比。
- **质量**：在哪些固定输入、哪些通道、什么阈值下通过。没测就记 NR，不写 0、不插值。

详细规则见 [autotune 流程](vla_autotune_pipeline.zh-CN.md) 和
[接入与验收](vla_onboarding.zh-CN.md)。
