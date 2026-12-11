# 逐记录独立抽样计划（iid_sampling）

用**逐记录、无状态、可重放的独立伯努利抽样（Poisson sampling）**取代
"每轮打乱后切固定批"的旧采样方式。旧方式下步内包含率只是 `批大小/总数`
的近似、最后一批变短，且换进程数或中断续跑时无法证明记录没有重复或遗漏。

完整的逐位算法定义见 [`SPEC.md`](./SPEC.md)；C 核心（`_native/native.c`）
与纯 Python 参照（`reference.py`）是规范的两份**互相独立**的实现，测试在
全部 `1000 × 2048` 个地址上逐字比对二者。

## 为什么这些性质成立

| 诉求 | 实现机制 |
|---|---|
| 逐记录独立决定 | 每个 `(seed, step, record)` 经域分离的三次 SplitMix64 派生独立随机字 `u`，`u < floor(q·2^64)` 才参与；判定输入互不重叠，事件相互独立 |
| 包含率可逐步变化 | `q(step)` 由调度器给出（常量 / 序列循环 / 函数），阈值逐布计算 |
| 实际包含率可核对 | 单记录参与概率恰为 `阈值/2^64`，与声明值之差 ≤ 2⁻⁶⁴；审计模块实测长程率 |
| 稳定可追溯身份 | 记录主键 `record` 即稳定身份；每条参与记录带 token `iid1:<step>:<record>:<u>`，任何人凭 `(seed, step, record)` 可重算验真；需要来源证明时可加 HMAC |
| 同种子重放一致 | 计划是 `(seed, n, q 序列)` 的纯函数，**没有 RNG 流、没有游标**，任意重放逐位相同 |
| 断点继续、不重不漏 | 检查点只存"已提交到第几步"和 token 流的可续算哈希链；恢复后从下一未提交步重算，已提交步不重复入账 |
| 进程数无关 | worker 数只决定记录轴的确定性分片（`record % workers`），不参与随机字派生；1/2/3/4 个进程合并出同一集合 |

## 快速使用

```python
from iid_sampling import PoissonPlan, CheckpointRunner, audit_plan

# q 可逐布变化：常量、序列（循环）或 callable(step)
plan = PoissonPlan(n=2048, seed=20261211,
                   schedule=[0.0, 0.05, 0.125, 0.3, 0.5, 0.75, 0.9, 1.0])

# 单步：参与记录与稳定身份
ps = plan.step(17)
ps.records                 # (..., 升序记录主键)
ps.samples[0].token        # b'iid1:000...:000...:15e0f4...'
plan.included(17, 1000)    # 单条记录的独立判定

# 高性能整计划生成：紧凑 int32 缓冲（验收的性能/内存路径）
bulk = plan.bulk(1000)
bulk.step_records(17)      # 缓冲上的零拷贝视图切片

# 独立审计：纯 Python 参照重算每一个地址、阈值、随机字、token
report = audit_plan(plan, steps=1000, rate_tolerance=0.005)
report.raise_if_failed()

# 崩溃安全续跑
runner = CheckpointRunner(plan, steps=1000, path="cp.json")
runner.run_all()           # 中断后用同一计划重新构造并 load()，从断点继续
```

## 后端

- **C99 + ctypes（默认）**：`_native/native.c`，无第三方依赖。批量入口
  `iid_plan_counts` / `iid_plan_fill` 两次调用生成整计划，写入一个扁平
  int32 索引缓冲和一个偏移表（整计划约 3.7 MiB）。
- **纯 Python（兜底/审计）**：`reference.py` 仅用标准库，逐字实现规范，
  在无 C 编译器的环境自动启用；测试要求两后端在每个地址上一致。

## 命令与验收

```sh
make build    # 编译 C 核心（gcc/cc/clang 任选可用者）
make check    # 48 个 unittest（含真实 spawn 多进程、恢复、统计检验）
make bench    # 性能与内存（内存在干净解释器里按真实驻留页计量）
make accept   # 端到端验收，打印 PASS/FAIL 表
```

### 本环境实测（1000 步 × 2048 条记录，2,048,000 个独立判定）

```
独立参照核对全部集合/随机字/token   不一致=0，token 验真失败=0
长程实际包含率 vs 声明均值           差 0.00046（预算 0.005）
完整计划生成 5 次中位耗时            约 12–14 ms（预算 200 ms）
干净进程真实驻留峰值                 约 21 MiB（预算 32 MiB）
单进程与 2/3/4 进程分步集合          完全相同
同种子重放 / 中断续跑                集合与 token 流逐位一致，无重无漏
q=0 与 q=1 边界                      分别恒为空集 / 全集
```

> 内存说明：容器内 `ru_maxrss` 高水位会被 cgroup/COW 页污染（父进程占用大
> 时子进程读数虚高到上百 MiB）。基准因此在一个**全新解耦的解释器**里读
> `/proc/self/statm` 的真实驻留页作为权威指标，`ru_maxrss` 仅作附带输出。

## 目录

```
iid_sampling/
├── SPEC.md            # 逐位算法规范（与语言无关）
├── reference.py       # 独立纯 Python 参照（审计基准）
├── identity.py        # Participation、token 验真、HMAC
├── engine.py          # PoissonPlan / BulkPlan、双后端、q 调度
├── runner.py          # 崩溃安全检查点与可续算 token 哈希链
├── audit.py           # 独立审计与包含率统计
├── multiproc.py       # 真实 spawn 多进程分片
├── acceptance.py      # 端到端验收
├── _native/native.c   # C99 核心
├── benchmarks/        # 性能/内存基准
└── tests/             # 48 个测试
```
