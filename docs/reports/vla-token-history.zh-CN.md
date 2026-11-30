# VLA 开发 Token 历史数据包

[单一结构化数据包](vla-token-history.json)保存 2026-11-15 原发布分组及
2026-11-16 三个重叠累计快照的完整 JSON 对象。原始逐模型五类计数、阶段、窗口、
usage 缺失数、归属依据、覆盖范围和迟到结算说明均未改写。原文件固定来源为
[`199376281801427abccbb307056b27e74eab1429`](https://github.com/20261023/FlashRT/tree/199376281801427abccbb307056b27e74eab1429/docs/reports)；
包内逐文件 SHA-256 可恢复并核对原 JSON／CSV 字节，Markdown 原文可从该提交读取。
11-15 原始报告的 JSON 已在本包内按字节校验，阶段来源从包内读取；现行统计输入只需传一次历史包。
历史延迟与各模型实验沿用 J 的[整合报告入口](2026-11-24-vla-autotune-final.zh-CN.md#a800-results)。

## 原发布分组值与中间快照

下表每列都是当时发布的**全过程累计值**，单位为精确 token 整数。
这些窗口从同一时刻开始，后列包含前列；四列不能相加。DM0.5 在最早窗口不属统计
范围，保留“未纳入”，不补成零。共有项保持 shared，不能只加五个模型当全部成本。

| 模型／类别 | 11-15 原发布 | 11-16 初次加列（中间） | 11-16 补接入后（中间） | 11-16 编译优化后（旧最新基线） |
|---|---:|---:|---:|---:|
| pi0 | 17,215,431 | 18,303,969 | 18,303,969 | 18,303,969 |
| pi05 | 42,477,950 | 42,477,950 | 42,477,950 | 42,477,950 |
| fastwam | 119,216,343 | 163,088,884 | 163,598,034 | 164,187,442 |
| hyvla | 770,394,792 | 773,133,518 | 773,133,518 | 773,133,518 |
| dm05 | 未纳入 | 54,711,940 | 88,028,775 | 116,318,116 |
| shared | 538,880,737 | 604,637,175 | 615,051,158 | 627,277,373 |
| 原发布合计 | 1,488,185,253 | 1,656,353,436 | 1,700,593,404 | **1,741,698,368** |
| 原发布非缓存合计 | 39,885,221 | 47,946,524 | 48,489,084 | **51,414,720** |
| 原发布 cache-read | 1,448,300,032 | 1,608,406,912 | 1,652,104,320 | **1,690,283,648** |

每列原发布合计与该列模型分组（含 shared）求和一致；这项核对没有重写原数。
cache-write 在这些已返回 usage 的记录中为 0。总处理包含重复缓存读取，不等于
新增 token、VLA 推理 token 或费用；非缓存合计也不是按价格归一化的账单。

所有窗口起点均为 **2026-11-08T14:20:41.449Z**，按消息创建时间截断。

| 原发布／包内 `snapshot_roles` | 截点 UTC | 北京时间 | 带 usage 记录 | 缺失 usage | 11-15 截点后完整增量记录／总处理 |
|---|---|---|---:|---:|---:|
| 11-15 原四模型及阶段来源 | 2026-11-15T12:12:39.409Z | 11-15 20:12:39.409 | 4,105 | 14 | 不适用 |
| 11-16 初次五模型中间快照 | 2026-11-16T08:48:53.180Z | 11-16 16:48:53.180 | 4,663 | 14 | 558／168,168,183 |
| 11-16 补接入中间快照 | 2026-11-16T09:48:57.044Z | 11-16 17:48:57.044 | 4,784 | 14 | 679／212,408,151 |
| 11-16 编译优化后旧最新累计基线 | 2026-11-16T13:02:44.308Z | 11-16 21:02:44.308 | 4,904 | 14 | 799／253,513,115 |

旧最新基线由 `previous_latest_cumulative_source` 固定到
`2026-11-16-vla-development-token-usage-dm05-optimized.json`，
SHA-256 为 `c492024f16717a3e1e009b3df50c609328e10e4f3d0fe17c53e92a5c0d905d49`。
这是历史基线，后续生成[现行四表](2026-11-25-vla-token-usage.zh-CN.md)时不刷新它。
读取器校验原 JSON 字节摘要、同名冲突和旧最新指针，保留四个原始身份及截点；
只把最后累计窗口计入总量，旧阶段明细只用于阶段归属。允许的累计等式为
**1,488,185,253 + 253,513,115 = 1,741,698,368**；
三份从 11-15 截点开始的完整增量彼此重叠，也不能相加。

## 保留的归属与范围说明

- 原生计数来自 OpenCode 2.2.7 assistant／compaction 的 usage 字段；模型归属是
  任务活动估算。专属子会话优先按任务标题；主会话优先按单模型工具输入，再看当前
  主题。共有、混合、压缩及公共协调不按模型数、代码量或延迟比例分摊。
  通用安装目录、被参考的另一模型源码以及共用 allocation 路径不视为专项归属。
  父代理工具回执转述的子代理 token 不再次计入。
- 11-15 范围为主会话加 69 个直接子会话，共 70 个；无 fork 或重复消息计数，
  排除旧父会话的两个子会话，包含九条主会话 compaction。10 月移植、
  真机部署、训练、下载等其他根任务不属于这批统计，不能解释成零成本。
- 三份 11-16 新增窗口分别覆盖 6／7／8 个会话，与旧窗口仅主会话重合，
  合并范围分别为 75／76／77 个。初次快照排除刚开始的 DM0.5 项目／FlashRT
  补接入；第二份包含补接入与正式计时；第三份再包含编译优化及配对计时、
  截点前协调与报告。每份均排除截点后的当前整理。
- 第二份有一条截点前创建的消息在取数时尚未结束，结束后读取真实 usage，
  截点保持不变。第三份在最近完成 provider step 的创建时间后 1 ms 截断，
  排除仍运行的消息。各增量最终无缺失；旧 14 条缺失（Hy 3、shared 11）
  始终保持未知，不能以 cache-write 为 0 推断缺失消息无消耗。
- DM0.5 第二份比初次快照增加 33,316,835 总处理／512,483 非缓存；
  第三份比第二份增加 28,289,341／1,667,773。这是活动归属差额，不能称为
  独立“纯编码成本”，也不能对同模型的多个后端／延迟测量点重复累计。
- 11-15 的 `stages` 是工作阶段，保留原名和计数，不冒充流水线 stage ID。
  `initial_adaptation` 的公共时间代理为 2026-11-08T14:20:41.449Z 至
  2026-11-09T09:56:32.719Z，不是各模型完成验收时间。四模型该阶段原值为
  pi0 16,849,618、pi05 33,433,601、FastWAM 32,129,035、Hy 17,007,184，
  shared 111,211,028；合计 210,630,466。Hy 后续排查 740,401,955
  （12,511,011 非缓存＋727,890,944 cache-read）仍是历史排查投入。
  DM0.5 没有历史接入阶段分解，现行四表保持 unknown。
- 原取数报告没有执行模型、测试或额外评审，没有读写会话数据库；本次封装的 CPU
  校验另记在[清理回执](../vla_autotune_cleanup.zh-CN.md#h-history-retention)。
  只公开聚合，不发布原始会话、提示词、工具正文、凭据或逐消息台账。

## 复现输入与原始文件恢复

从历史包独立生成只有冻结历史的四张表（无需 Torch／GPU）：

```bash
python -m flash_rt.vla.autotune.token_usage report \
  --history docs/reports/vla-token-history.json \
  --segments devlocal/h-history/empty-segments.jsonl \
  --run-start 2026-11-24T02:21:18.867Z \
  --cutoff 2026-11-24T03:57:08.343866Z \
  --output devlocal/h-history/frozen-history
```

这里 `empty-segments.jsonl` 应不存在或为空；输出总处理仍为 1,741,698,368，
四表中的历史阶段和缺失数可独立复算。要复现 H 的 03:57 原发布四表，使用当时
已有的私有原生聚合投影（不公开逐消息文件），固定相同截点：

```bash
python -m flash_rt.vla.autotune.token_usage report \
  --records devlocal/platform/token-usage-native.jsonl \
  --segments docs/vla_autotune_token_segments.jsonl \
  --history docs/reports/vla-token-history.json \
  --run-start 2026-11-24T02:21:18.867Z \
  --cutoff 2026-11-24T03:57:08.343866Z \
  --output devlocal/h-history/reproduced \
  --require-attribution
```

原生投影的收集摘要固定 1,400 条、23 条 usage 缺失；SHA-256 为
`d36a8fc2c533813c758560b7060a962de6fee1782d4aafed985f29a195c15465`。
此命令复算同一窗口，不移动当前报告截点，也不重新读取正在结算的消息。
复现 H 输出需要拥有该私有投影；公开包独立支持原历史数值与四表复算，
不把私有逐消息数据的未公开伪装成公开全量复现。

九个撤下入口逐项列于[清理映射](../vla_autotune_cleanup.zh-CN.md#h-history-retention)，
`archived_artifacts` 保留每个原路径、字节数和 SHA-256。取回任何一个原文的方式：

```bash
git show 199376281801427abccbb307056b27e74eab1429:docs/reports/2026-11-16-vla-development-token-usage-dm05-optimized.json
git show 199376281801427abccbb307056b27e74eab1429:docs/reports/2026-11-16-vla-development-token-usage-post-dm05.zh-CN.md
```

无需 Git 的 JSON 恢复也可从 `snapshots` 选择原 `source`，按包内
`snapshot_encoding` 序列化 `data`；重建 CSV 时按 `models` 的原始顺序输出
`model,input,output,reasoning,cache_read,cache_write,uncached_work_tokens,all_processed_tokens,usage_records,missing_usage_records`，
使用 UTF-8 和 LF 换行。CPU 回归实际校验三份 JSON／CSV 的原始摘要，
不是只比较总量。

## 2026-11-30 合并：现行表与移出工作树的文件

**现行表只有一份**：[2026-11-25 截点](2026-11-25-vla-token-usage.zh-CN.md)（原生截点
2026-11-25T16:27:52Z）及其同名 JSON 与四张 CSV。另有[工作段日志](../vla_autotune_token_segments.jsonl)。

下面 11 个文件已从工作树移出。它们**没有被重算或改写**，原字节固定在提交
[`ace7e6decc4d`](https://github.com/20261023/FlashRT/blob/ace7e6decc4db3f51772c448f44df80d7d509b98/docs/reports)，可用 `git show ace7e6decc4d:docs/reports/<文件名>` 恢复，并按下表的字节数和
SHA-256 核对。

- 11-15 一组：JSON 已作为第一个快照封入本包（`snapshots[0]`，摘要相同），Markdown 与三张
  CSV 是同一窗口的另一种呈现。
- 11-24 一组：与 11-25 同一起点（2026-11-24T02:21:18.867Z）的较早截点（15:21:33Z）。两者是
  包含关系，**不能相加**；11-24 的数字仍是它自己截点下的有效发布值，引用时注明截点。

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `2026-11-15-vla-migration-token-usage-counters.csv` | 450 | `b687a2ca2083afc6444a4f4c2bc0db1c6dfef7b5a4a6a1733a441241ea17218c` |
| `2026-11-15-vla-migration-token-usage-stages.csv` | 1174 | `94bf4c21a34c9d475429d2105f9a802f7df3aeb958541fdf87d4a8e0c6f0d7a9` |
| `2026-11-15-vla-migration-token-usage.csv` | 689 | `d4c414e60ce7fbc86bffaf679b3fd130b91413affdc6ed99fbc4c8764a11dc6e` |
| `2026-11-15-vla-migration-token-usage.json` | 15615 | `28e8d9cdf2386814ba24d04228cd5156cb3c998e4a4f701a2262db931f4e7a7a` |
| `2026-11-15-vla-migration-token-usage.zh-CN.md` | 5859 | `69e8d1bfade0bfefbe2fb18740b79e2d965dcc975b14846b7e4d7d2f9bb2830e` |
| `2026-11-24-vla-token-usage-method-model.csv` | 572 | `7bbb106c937679b50fc8005bbcca99a605095eca4a63876d00f03b1cb72a0ef6` |
| `2026-11-24-vla-token-usage-model-lifecycle.csv` | 1110 | `9210a4452cc308fb855addda7ce0e0cc58a7fb26ffb7bbbf23243ed02aab91fe` |
| `2026-11-24-vla-token-usage-model-stage.csv` | 851 | `89e731fc55ee56828af127c13ebf6d448a009b30b62fd5cf2756432d1e74ba4b` |
| `2026-11-24-vla-token-usage-onboarding-trend.csv` | 791 | `1e5032901cbf1b1b6dbff600f4f08a15ea45e034eb6b221c6859c5efa4e6d179` |
| `2026-11-24-vla-token-usage.json` | 57228 | `781803e2a133d68c459644b8dac48b7bb84fa61936a1bb9fdc61feddbe74ea5e` |
| `2026-11-24-vla-token-usage.zh-CN.md` | 3780 | `a295f876f295d7e886e8926b7475d24e9e900c4aabe0c98c07e52fb9f06d51ec` |

