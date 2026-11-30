# 通用 VLA 平台验收进度

开发分支 `autotune/complete` 的起点为 `199376281801427abccbb307056b27e74eab1429`。包含该基线的 fork 为 `20261023/FlashRT`；2026-11-30 起本地 `origin` 已直接指向该 fork 的 SSH 地址（原先指向 gh-proxy 代理，连接失败）。

## 本轮交付约定

推送目标是用户的 fork（`20261023/FlashRT`）。
根据用户最新指示，后续提交采用跳过测试的工作流。保留此前 CPU 测试和全仓收集记录作为历史证据。
GPU 作业的自然终态、源码身份和动作数组复算仍是性能与质量验收的依据。
每轮开工先读此文件，收口时更新勾选状态、删除原因、作业、阻塞、token 和下一步。

## 验收清单

### 2026-11-30 人工 H4 执行与仓库精简

本轮由用户逐项授权，agent 执行。**这不是新的测量轮次，没有提交 GPU 作业，没有产生新的延迟或质量数字。**

- [x] **H4 合入。** `autotune/complete` 已合入 `dev/vla-autotune-flashrt`（合并提交 `dd7cc5b`）。dev 独有的三个 Slurm 提交（`9041ee8`、`119f439`、`a9de661`）的内容此前已由 `6cdafaa` 带入工作分支，`flash_rt/vla/autotune/slurm.py` 两侧逐字相同，因此本次合并不改变单节点作业策略。10 处冲突按两条规则处理：A 阶段退役的五个作者计时与 Hy 诊断脚本取删除（替代入口为 `examples/vla_autotune/author_baseline.py`）；四处 srun/时限改写与 `author.py` 取工作分支一侧，后者已改为经 `require_gpu_allocation()` 判断分配。
- [x] **H4 默认配置（部分）。** π0 在调用方未指定步数时改为 Euler 2（`flash_rt/vla/adapters/pi0.py:NUM_STEPS_DEFAULT`，spec 的 `head.defaults` 同步）。依据是作业 `359987` 的 26.1 ms 对 40.1 ms，七请求双门通过。**未改动前端常量 `NUM_STEPS_DEFAULT`**：π0.5 同名共用且无合格 winner，π0 另用该常量判断 legacy output-scale 分支。
- [x] **后端 option 默认值一律不改**，由用户决定。Hy 的 winner 是 Euler 8 与 SM80 融合的组合，单独改步数而不开融合的配置从未测量；DM0.5 与 FastWAM 的 compile、graph、文本 KV 同理。这些 option 仅在 A800 上验证过，全局打开等于让未验证硬件默认走未验证路径。推荐配置写在文档里。
- [x] **A 精简。** 删除 1090 个文件、约 317k 行：经静态 import 闭包确认本项目不触达的代码与文档。闭包的关键判断是 `flash_rt/hardware/__init__.py` 的 `_PIPELINE_MAP` 不构成 import 边——`pipeline_for` 全仓无调用点，`load_model`/`VLAModel` 仅存在于 `flash_rt/__init__.py` 的惰性分支而 VLA 路径从不请求。**`csrc/`、`CMakeLists.txt`、`cmake/` 全部保留**：它们是快照身份的 native 输入，裁剪会使全部历史快照指纹失效。`LICENSE`、`NOTICE`、`CITATION.cff` 及第三方 provenance 未动；`training/_vendor/openpi_pi0_pytorch/` 因被 π0/π0.5 spec 引作许可来源而保留。
- [x] **I 通用性。** 新增[在你自己的机器上运行](vla_autotune_running.zh-CN.md)，按环境类型给步骤，并写明换硬件后必须重测基线、重跑双门、重做分游 profile。README 与 CONTRIBUTING 重写为本 fork 的实际范围。站点专属取值（登录路径、分区、账号、解释器路径）移入 git 忽略目录，不进仓库。
- [x] **K 依赖结论。** 原"缺六样依赖"清单得自本地 macOS，不代表实际测量环境。实测该环境已具备 `ml_dtypes`、`pandas`、Pillow 与 `flash_rt_kernels`，`libcudart.so` 随 CUDA 模块加载即可用；唯一缺项 `flash_rt_fp4` 面向 FP4，A800（SM80）不支持，归入原有"硬件做不到"。按用户指示不安装依赖，K 改为纯文档收尾。
- [ ] **K 待决。** 清单首条要求 `AGENTS.md` 的 CPU 测试全部通过，与用户后续"跳过测试"的指示冲突，需人工定夺。
- [x] **J 结项报告。** 见[结项报告](reports/2026-11-30-vla-closeout.zh-CN.md)：六模型结果、全过程成本 2,447,917,100（三段不重叠相加）、决策归属（agent 61、human 8，agent 无 accept/merge）、人工干预下界 9 次。历史逐点归属与完整干预次数为 NR。
- [ ] **H 收口。** `docs/vla_autotune_token_segments.jsonl` 有 49 条 start、30 条 end，19 个工作段未关闭，其 token 落入 `unattributed`（最新截点 38,337,089，占 6.9%，另有 76 条缺失 usage）。未关闭段按阶段为：shared/framework 7、measurement 6、migration 3、onboarding 2、debugging 1。三个 migration 段关闭后，Hy 的 Turbo/Flex 与 DM0.5 的 Sage 这三条被否定路线才有成本数字。关闭时间须取实际结束时间，agent 无法替代判断，留待人工。
- [x] **A 收口。** token 现行表只保留 11-25 一份。11-15 一组的 JSON 已按字节封入历史包；11-24 一组是同一窗口更早的截点，不能与 11-25 相加。两组 11 个文件移出工作树，未重算，字节数与 SHA-256 记在[历史包说明](reports/vla-token-history.zh-CN.md)末节，旧链接改指固定提交 `ace7e6d`。
- [x] **A 补漏（2026-11-30 第二次）。** 静态检查发现 `fb5207f` 精简后仍有 19 个脚本、10 个测试 import 已删模块（Thor/FP4/AMD/NPU/Qwen/Chameleon、`flash_rt.api`、`torch_reference`、ProbeFlow 示例），已删除；`tests/test_fastwam_gemm_plan.py` 仍调用的 GEMM plan smoke 恢复到 `examples/vla_autotune/gemm_plan_smoke.py`。现在 tracked Python 中每个 `flash_rt` import 都能解析到 tracked 文件或编译扩展。`pyproject.toml` 的 extras 收缩为 torch/jax/flash-attn。**本次仍未运行 pytest**，静态解析不等于测试通过。
- [x] **I 通用性（第二次）。** skill、指南和示例中的站点值（N46H2 手册、`gpu_a800`、`$GPU_LOGIN`、`srun -n 1 -c 8`）改为占位符和单卡 `sbatch` 写法。**发现并写明一处真实限制**：`batch.py`、`worker.py` 与作者计时和校验脚本只认 Slurm 分配，运行指南原先声称本地单卡可直接运行是错的，已改正，并写明不得伪造 `SLURM_*` 变量。让 harness 接受非 Slurm 分配是单独的 harness 变更，待人工决定。harness 内 `SlurmResources` 默认分区 `gpu_a800` 与 ForgeKernel 脚本注释也属此类，未改。

本轮状态表更新：A 精简与收口均完成；I 文档已补，第三方独立走通一次仍缺证据；J 已完成；H、K 待人工。B/C/D/E/F/G 的状态沿用 11-25 截点，本轮未重新测量。

下文 11-24 的 K 收集错误表中，FP4 两项（`test_pi05_decoder_fp4_kernels.py`、`test_pi05_fp4_fusion_kernels.py`）和三个 Chameleon 测试已随所测模块一起删除，`test_fp4_integration_meta.py` 与 `test_recap_async_camera_map.py` 已不在仓库中。剩下的 `test_pi05_cuda_graph_modes.py`、`test_pi05_probeflow_frontend.py`（`ml_dtypes`）和 `test_pi0_probeflow.py`（`libcudart.so`）只是本地环境缺依赖，测量环境中已具备。

### 2026-11-26 00:27 北京时间阶段交付

本次交付按用户要求先发布现有成果。**规划假设为 SmolVLA 的四请求配对已结束**。调度实况为 364125 仍在排队，已运行 0 秒。四请求作者 377.8 ms，原源码 eager 首尾 383.1 / 378.3 ms，保存数组均通过双门。专家图时延、回放验收、onboard verify 回执和优化收益均为 NR。若配对实测通过，下一步是以合格配置为起点执行 16 请求扩展回归，并按分游 profile 选择优化方向。

[五模型与 SmolVLA 实测明细](reports/2026-11-25-vla-regression.zh-CN.md)包含五项原模型回归全部 19 个测点。π0、Hy、DM0.5、FastWAM 各有通过双门的配置，π0.5 尚无合格 winner。新提交的九项 Slurm 作业在此截点均为 PENDING。保留原作业和回收器。本轮无删除。

[本轮成本表](reports/2026-11-25-vla-token-usage.zh-CN.md)原生截点为 2026-11-25T16:27:52.000000+00:00，已知总处理 552,093,919，非缓存 28,437,599，未归属 6.94%，缺失 76 条。决策日志现含四条人工记录，其中两条直接涉及 SmolVLA（接手排查顺序、本次交付假设）。H4 由用户决定。

### 2026-11-25 18:52 北京时间阶段收口

- [x] A 清理映射与链接复核。相对起点 82 个已删除路径，当前跟踪 Markdown 到这些路径的相对链接为 0，失效跟踪 symlink 为 0。保留项和逐文件删除理由见清理清单。本轮无删除。I 的 vendor 清单复核为 5 个上游、91 个文件。
- [x] B 共同包装基底下的 schema 3 复现已从保存数组复核。359805 首尾 112.3 / 110.6 ms、候选 96.1 ms，20 项算子 gate 通过。原 plan 未绑定旧作者文件；补充对照采用已验证的 360007 作者输出。快照与精确父子提交的差异见[复核报告](reports/2026-11-25-vla-regression.zh-CN.md)。
- [ ] C/F 从已验收的 incumbent profile 发现 π0 的视觉投影与语言前缀、Hy 的 ViT 与 merger 共用区间。拆分仅在诊断图内执行，沿用原推理代码与相同输入的输出校验。364152 重测 π0 E10/E2/E10；364156 重测 Hy E8 首尾。两项均有新 plan 和回执。π0.5 新候选作业 364146 对齐状态分词宽度，四个冻结请求和双门保持原值。详见[π0.5 排查](reports/2026-11-25-pi05-author-prefix.zh-CN.md)。
- [ ] G 364125、E 364131 → 364132、F 364133 仍待调度。364125、364146、364152、364156 已关联专用终态回收器。等待阶段不计作质量或停止条件。本轮沿用 10:43:36 UTC 的 H 截点；当前模型段使用各自的原生 Codex 会话编号。下一步检查 SmolVLA 回放与 NFE，在合格后执行 onboard verify。

### 2026-11-25 18:45 北京时间复核

- [x] C/F 完成五项已返回回归的保存数组、作者来源和分游覆盖复算。19 个测点中 π0.5 的三个点、Hy E7 和 FastWAM E16/E18 被拒。四个模型保留当前 winner，待人工 H4。详见[逐点质量表](reports/2026-11-25-vla-regression.zh-CN.md)。
- [x] G 已修复作者入口部署和异机回收。361529 全部四个 worker 缺失，361896 的两份 eager 通过双门且 graph 失败。原 ledger 和原始包保存在私有目录。
- [ ] G 专家图同卡验收。旧 drained 计划四项均为 proposed，无回执。完整基线源码中的作者入口已核对。新实例 `ed2d45b2-e99b-4627-be1f-337e08ba2a24`，作业 364125，四请求摘要 `9e15470747423c3dc68f4ae1cb8d0ad4203c5664bee235bbf4d2586114887b92`，两个 ready 快照沿用 155a88237f83362e61ec 和 b57bebec4178ee3aaf62。下一步等自然终态，再核对配对回放、NFE、双门与 profile。
- [ ] E/F Sage 原 wheel 的二进制与 RECORD 一致，源码目录遮蔽安装包；新链 364131 → 364132 已提交。FastWAM 空缓存重测 364133 已核对 venv 解释器。π0.5 正在核对作者和项目分词长度差异。
- [x] H 截至 10:43:36 UTC 的四张表已续接原生会话。总处理 481,216,052，非缓存 28,064,308，未归属 4.71%，缺失 76 条。历史冻结量与空档继续单列。两条原有人工决策保留。见[用量与四表](reports/2026-11-25-vla-token-usage.zh-CN.md)。
- 本轮无文件删除。外部生成凭据、A800 FP8/NVFP4 与 H4 仍按原 BLOCKED 清单管理。A/B/D/I/J/K 的结项状态沿用下表；B 另需区分历史作者证据与当前回归。

### 2026-11-25 17:12 北京时间交接截点

Slurm 已返回五模型回归。下表取自已回收的控制器 `summary.json`，延迟为同一作业的中位数。正式结项还需复核数组、来源、阶段覆盖和各模型停止条件。下文 11 月 24 日的排队记录保留为历史。

| 模型 | 作业 | 回收结果 |
|---|---|---|
| π0 | `359987` | 七输入 E10 40.1 ms → E2 26.1 ms，E10 复测 40.2 ms。E2 通过项目和作者两道门。 |
| π0.5 | `360012` | E10 41.9 ms、E8 38.4 ms。首测 E10、E8 和复测 E10 均未通过作者门，当前无 winner。 |
| Hy | `360007` | 融合 E8 首尾 97.4 / 96.7 ms，双门通过。E7 未过作者门，E9 更慢。 |
| DM0.5 | `360006` | compiled + graph E10 首尾 96.8 / 96.3 ms，双门通过，保留基线。 |
| FastWAM | `360054` | E20 首尾 128.1 / 127.9 ms，双门通过。E16、E18 两道门均失败。 |
| SmolVLA | `359991`、`361896`、`361529` | r1 配置加载失败。r2 的作者 377.8 ms、eager 首尾 383.1 / 378.3 ms，eager worker 报双门通过。整策略 graph 在复制未 pin 的 CPU 掩码时失败。专家图作业因部署目录缺作者入口而提前退出。接入和优化待完成。 |

`359805`、`359812`、`359816`、`359958` 的复现或诊断作业已结束。`359812` 的 Flex gate 为 FAIL，实测调用点约占 1%。`359809` 构建后导入 `_fused` 失败，`359829` 为 `DependencyNeverSatisfied`。`359953` 在 FastWAM 依赖加载阶段失败。下一轮优先修正 SmolVLA 作者入口和外部 ModelSpec 的结果导入，再使用配对快照核验 graph。继续核对 π0.5 作者域及数值诊断。此交接轮无删除，token 最近发布截点仍为 11 月 24 日 15:21:33 UTC。

| 项 | 状态 | 完成所需证据 |
|---|---|---|
| A | 已清理脚本，收口中 | 31 个旧脚本退出，历史报告正文已整合；token 快照合并及最终链接复核进行中 |
| B | CPU 已验，GPU 实验排队 | `4ec71d02` 强制快照；`c8d868cd` 修复仓库合法内部 skill 链接导致快照拒绝的问题；历史对照见下表 |
| C | 接口已提交，GPU 回归中 | 五份模型声明、特征工具、原作者适配器和 profile 已接通；五模型仍需各自实测并复算 |
| D | CLI 和两类头的 CPU 验收已通过 | `9888bf51` 包含两类主要头、三种骨架、校验和指南；生产接入证据跟踪 G |
| E | 工具路由和离线环境已验，等待算子实测 | ForgeKernel 五处 SM80 补丁和 KernelAgent venv 已落地。`dd6cad89` 按调用点路由三种 attention。AITune 的 CUDA 12.8 环境通过 `pip check` 和 CPU 导入 |
| F | 实验进行中 | 七输入 π0 作者／项目双门槛、FastWAM 空缓存、π0.5 中间量采集已提交 |
| G | 首次 GPU campaign 已提交 | 真实 LIBERO 图像、state、任务和固定噪声。首轮配置预检曾失败，`aad3312a` 已修复作者和项目前端的配置加载，真实配置 CPU 测试均通过 |
| H | 本轮已更新，结项待刷新 | 15:21 UTC 截点的已知用量未归属占 2.57%。历史窗口和旧累计基线归入数据包，保存原始摘要 |
| I | 流程代码与 CPU 验证已提交 | `4224f1c6` 固化按游选优、快照、预算和停止规则；新工具适用条件已写进路由文档 |
| J | 待验收 | 模型结果、全过程成本、决策归属、干预次数与新模型验收报告 |
| K | 待验收 | 历史 CPU 检查和收集问题已归档。待 GPU 结果落地后复核与 H4 交接 |

## 工作顺序

先核对 A 的引用与历史证据，同期准备 B 的 GPU 作业和 H 的逐段计数。C 提供模型声明接口后，D、E 和 G 共用同一接口。新 harness 冻结后，F 和 G 重新测量对应基线。J 合并历史报告，A 再删除归档，最后核对 K。

## 删除、作业与 BLOCKED

逐文件删除及保留原因见[清理清单](vla_autotune_cleanup.zh-CN.md)。旧的三个作者计时脚本统一到 `examples/vla_autotune/author_baseline.py`，DM 旧产物按原脚本 SHA 校验。当前首次 GPU 验收冻结在 `03d24c2d0899a10bbb30432656f1d2084135d0df`，harness tree `0f103bd8db67997d14d81bef882851acab176e63`。

| 作业 | 目的 | 是否计入优化结果 |
|---|---|---|
| 359805 | Hy 历史融合，schema 3，双快照原生构建及算子验收 | 待终态。原始 `315ce89` 缺 registry 接线，旧父提交的快照检查也拒绝它自己的技能链接。此作业的共同包装基底和最小接线已单列，不把它冒充两个原始提交的精确直接对照 |
| 359809、359829 | DM0.5 Sage 隔离环境构建、视觉注意力验收 | 未产生模型延迟 |
| 359812、359816 | Hy Flex、Turbo 注意力热点与算子观测 | 诊断作业，未产生模型 winner |
| 359953、359958 | FastWAM 空编译缓存与 π0.5 首个偏离层 | 诊断作业，等待结果 |
| 359987、359991 | π0 同卡原作者 E10／项目 E10/E2，SmolVLA 新接入验收 | 已提交，待 ingest 和动作复算 |
| 360006、360007、360012 | DM0.5、Hy、π0.5 当前配置回归 | 三份控制器提交回执均为 `acknowledged`，调度器在 04:37 UTC 显示三项均为 `PENDING (Priority)` |
| 360054 | FastWAM 八输入 E20 → E16 → E18 → E20，加原作者 E20 | 控制器已提交，`sacct` 回读 `PENDING`。该作业使用稳态缓存；空缓存成本由 359953 测量 |
| SmolVLA 第二轮 | 使用 `aad3312a` 的 ready snapshot `f98c0ba181a2a96063ff`，schema 3，参考 → CUDA Graph → 复测 | 已通过来源与计划预检。首轮 359991 自然结束后提交，届时取得新作业号 |
| 361529 | SmolVLA 动作专家图，schema 3 | 已确认提交。作者 → 原源码 eager → 候选图 → 同候选源码 eager → 原源码复测。四个真实请求与前轮相同，等待结果回收 |
| SmolVLA 动作专家图后续候选 | 独立 worktree 提交 `dae7e720`，快照 `b57bebec4178ee3aaf62` | 已物化并核对源码身份。捕获 warmup 和请求失败时收拢 CUDA 工作，首次有效输出后才登记图缓存。后续按 `361529` 实测决定验证范围 |

**BLOCKED 项**包括 KernelAgent／ForgeKernel 缺少可用于生成的已授权 LLM 凭据，A800 无法执行 FP8/NVFP4，以及 `dev/vla-autotune-flashrt` 的 H4 合入与默认配置变更需要人工决定。工作分支的 fork 推送权限已验证。

## 轮次

| UTC | 工作 | 验证 | Token |
|---|---|---|---|
| 2026-11-24 开工 | 核对基线与用户规则，建立主会话及子会话工作段，读取五模型历史结果 | 基线 CPU 套件 606 passed，5 skipped。消息 API 核实 `tokens.input/output/reasoning/cache.read/cache.write` | 第一次主会话截点 16 条已完成记录，总处理 9,255,748，非缓存 1,365,828。后续窗口由 H 重算 |
| 2026-11-24 03:57 UTC 成本截点 | A 清理、B 准入、C 模型声明、D 接口及 E/G 准备 | 分段 CLI 和证据测试通过，未归属占已知处理量 0.74%；23 条 usage 缺失单列 | 本轮累计总处理 190,213,718；历史冻结总处理 1,741,698,368；中间空档按任务估算归属 154,124,813。不是三份可以重复累计的快照 |
| 2026-11-24 冻结轮 | 独立暂存树逐提交运行 CPU 套件；优先切出可实测的模型接入与双门槛版本 | `17d6bf6d` 647 passed；`4ec71d02` 670 passed；`9888bf51` 786 passed；`03d24c2d` 800 passed、6 skipped；外部安装资产 `d16ff819` 752 passed、6 skipped。vendor 核实 91 文件／5 上游 | 本轮增量待下次原生 usage 截点结账 |
| 2026-11-24 04:37 UTC 恢复核查 | 已将阶段代码推送至 `20261023/FlashRT` 的 `autotune/complete` 分支，`git ls-remote` 回读为 `d16ff819df200b3220cd68c883478a7eff10e39d` | 12 个关联作业均待分配，其中 359829 等待前置构建。历史整合逐项复查通过，29 个历史延迟点含 28 个实测和 1 个 NR | 延用 03:57 UTC 已结账数字，本段计入 K |
| 2026-11-24 05:17 UTC 进度与用量 | SmolVLA 配置分派修正，补齐 FastWAM 提交，历史归档，阶段选择器和 attention 路由 | `aad3312a` 802 passed、8 skipped，另有 2 条真实配置 CPU 测试通过。`1b1395ef` 752 passed，`4224f1c6` 785 passed，`dd6cad89` 889 passed。13 项关联 Slurm 作业等待，12 项优先级、1 项依赖 | 本轮 380,783,504 总处理，22,672,528 非缓存。未归属 5,710,916（1.50%），57 条缺失。另计旧累计 1,741,698,368 和估算归属空档 154,124,813 |
| 2026-11-24 15:07 UTC 工作树恢复 | 从已推送的 `f38e2232` 恢复 `autotune/complete`。重启作业观察，恢复阶段选择器的算子证据入口 | 恢复后的 CPU 套件 786 passed、6 skipped。调度器回读 13 个作业仍在排队。SmolVLA 修正版计划和提交脚本均保存在集群 | 本段已记账，待下次用量截点汇总 |
| 2026-11-24 15:13 UTC 调优准备 | 固定 SmolVLA 视觉、前缀和两种 action attention 的形状、mask 与数值路径 | SmolVLA 实际 CPU 处理器走完四个固定请求，未加载神经网络或初始化 CUDA。CPU 路由将视觉列为可迁移，三个混合精度调用点给出拒绝原因 | 计入工具路由与声明工作段 |
| 2026-11-24 15:21 UTC 恢复后用量 | 重取 OpenCode 原生消息并重建四张表。`39148049` 支持用合并区间的上限判断是否仍可选游 | `39148049` 的规定套件 788 passed、6 skipped。原生消息重读可复算 05:17 截点的所有已知计数 | 本轮 430,726,943 总处理，25,507,871 非缓存。未归属 11,069,881（2.57%），69 条缺失。05:17 截点曾见一条无 usage 记录，本次重读未返回，原截点保留原观测 |
| 2026-11-24 15:31 UTC SmolVLA graph 排查 | Transformers 固定版本的视觉位置编码使用 CUDA 布尔索引，SDPA 还根据掩码的 `.all()` 做 Python 分支。独立候选 `14b8e093` 将捕获边界收至动作专家的 Transformer | 候选 CPU 851 passed、6 skipped。CPU 模拟验证了变化输入、每请求缓存刷新和回放次数，实际 CUDA Graph 仍待 GPU。基线 `155a88237f83362e61ec` 与候选 `6dcc72adfcdbc1afcefa` 使用同一 harness | SmolVLA `debugging` 段 |
| 2026-11-24 15:56 UTC 接入对照与交付约定 | `37c4c81f` 支持将四个真实请求扩展至 16 个请求，新增噪声、亮度和终止标点对照。后续只向用户 fork 推送，跳过 CPU 测试 | 真实数据已生成 16 个请求，原四个的图像、state、文本和噪声逐项一致。后续回归等待原作业终态 | SmolVLA `onboarding` 段，待下一次截点 |
| 2026-11-24 16:00 UTC 独立评审 | 根据评审检查首次捕获失败、缓冲区复用和图缓存容量。修正保存在新的候选快照 | 源码身份核验通过。按用户指示跳过 CPU 测试，GPU 结果仍待调度 | 计入 SmolVLA 接入和排查，待下一次截点 |

调度器在 11 月 24 日 23:16 北京时间预计 Hy 快照作业于 11 月 25 日 09:10 开始，五个现有模型及 SmolVLA 的回归于 11 月 26 日 04:43 开始。观察器和回收器已恢复。进度随作业分配变化，终态和动作复算更新到 [整合报告](reports/2026-11-24-vla-autotune-final.zh-CN.md)。

**K 全仓收集检查**在同一 CPU 环境（PyTorch `2.11.0+cpu`、NumPy `2.5.4`、pytest `9.2.0`）分别对精确提交执行 `python -m pytest --collect-only -q tests --tb=short`。指定起点 `1993762` 收集 3,995 项，`00685ce6` 收集 3,362 项，恢复后的 `0346528e` 收集 3,415 项。三次报告相同的 10 个测试文件收集错误。阶段 CPU 套件的通过数见轮次表。

| 涉及的测试文件（`tests/` 下） | 当前环境缺少 |
|---|---|
| `test_pi05_cuda_graph_modes.py`、`test_pi05_probeflow_frontend.py` | `ml_dtypes` |
| `test_pi05_decoder_fp4_kernels.py`、`test_pi05_fp4_fusion_kernels.py`、共享算子 `test_fp4_integration_meta.py` | 编译扩展 `flash_rt.flash_rt_fp4` |
| `test_pi0_probeflow.py` | CUDA 运行库 `libcudart.so` |
| `test_recap_async_camera_map.py`（π0.5 trainer 的相机映射） | `pandas` |
| `test_chameleon_contracts.py`、`test_chameleon_thor_vqgan_backend.py` | Pillow |
| `test_chameleon_thor_fused_kernels.py` | 编译扩展 `flash_rt.flash_rt_kernels` |

工作段以用户任务消息的原生 UTC 时间 `2026-11-24T02:21:18.867Z` 为起点。历史 token 窗口保留其原有来源和计数口径。

### 2026-11-25 18:57 北京时间接入验收准备

- [x] G 在私有目录保留原始接入 manifest、四个相对路径 fixture 和实现文件，再按本地副本位置执行静态 `onboard check`，回执为 `ready_for_measurement`。异机 verifier 读取 worker 记录时采用计划内声明，原始 candidate/ledger 标识保留。
- [ ] 已准备 364125 专用回放核对，要求同一快照 graph/eager、每次 NFE 与实际专家回放均为 10、同一图按请求累加、输入改变时 public 动作随 eager 改变。实际运行和 `onboard verify` 等待原作业终态。
- 人工账本共三条记录，含初始规则、fork 与测试流程更正、本次接手的排查顺序。其中最后一条直接涉及 SmolVLA。人工 H4 仍待决定。
- 本轮无删除。H 最近一次跨来源截点为 10:43:36 UTC，SmolVLA onboarding 已归属 67,157,968 总处理 token，接入完成时间待实测回执。新增工作段在下一次截点重算。

### 2026-11-25 19:00 北京时间 Hy 输入候选

- [x] 360007 七请求的每例原始输入为三路六帧 RGB8。首尾的视觉前输入准备分别为 30.7 / 31.1 ms，视觉后均为 2.4 ms。
- [ ] 独立候选 67eb659a 在上传 RGB8 后执行原归一化。364177 已提交，schema 3 使用同一 harness 的基线和候选快照，原七请求、原作者 E10 对照与项目 E8 首尾均保留。详情见[Hy 专项报告](reports/2026-11-25-hyvla-host-input.zh-CN.md)。该作业与仅测量基线分游的 364156 目的不同。
- 本轮无删除。token 续记子会话的 Hy host.input 段，待下个原生截点结算。下一步等当前作业自然终态并按原 gate 复算。

### 2026-11-25 19:05 北京时间原生用量复核

- [x] H 在四份真实 Codex rollout 中核对逐请求原生记录、thread ID 与累计/末次计数。子 rollout 同时带有自身和继承的父 header，旧读取器把子会话用量归到父段。现按本 rollout 首个 header、匹配的原生 thread ID 和响应指纹归属，去重后重建四张表。
- 10:43:36 UTC 旧截点的 481,216,052 总处理与 28,064,308 非缓存保持一致。更正后未归属为 4.76%，SmolVLA onboarding 为 64,792,221。原来的 4.71% 与 67,157,968 是更正前记录。
- 新截点 11:03:00 UTC 总处理 517,600,538，非缓存 28,257,434，未归属 4.63%，缺失 76 条，SmolVLA onboarding 累计 70,158,230。公开材料只发布聚合数。本轮无删除。GPU 结果与停止条件仍按终态独立复核。

### 2026-11-25 19:08 北京时间独立算子观测

- [ ] E/F DM0.5 原 compiled + graph E10 前缀占诊断 wall 的 34%。作业 364193 已提交，使用原四请求、固定源码和独立离线 AITune 环境，采集前缀层及 K/V 写回，比较 candidate 与现有实现。待观测真实算子延迟和质量，再决定模型级 schema 3 实验。见[算子方案](reports/2026-11-25-dm05-prefix-aitune.zh-CN.md)。
- [x] I 接入指南和技能增加了完整作者入口部署、venv 路径与异机回收说明。本轮无删除，无新增权限阻塞；工作段已登记，增量待下一截点。G 等待同一 A800 作业。
