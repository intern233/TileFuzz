# TileFuzz

[English](README.md) | 简体中文

**TileFuzz** 是一款面向 GPU Tile DSL 的特征切片（Feature-Slice）编译器模糊测试工具，在同一套统一架构下同时支持 **TileLang**、**Triton** 与 **cuTile**（`cuda.tile`）。

## 核心设计

1. **解耦的特征切片架构（`tilefuzz/slices/`）**
   - 内置 32 个特征切片（原 29 个核心/特性切片 + **`special`** IEEE-754/整数边界值切片、**`strided`** 非连续步长视图切片、**`pipeline`** 多阶段生产者-消费者融合流水线切片），每个切片将离散旋钮空间解耦为**语义旋钮**与**降级/调度旋钮**。
   - **AST 自动内省编译选项组合（`tilefuzz/slices/optspace.py`）**：运行时静态解析已安装 DSL 的 `PassConfigKey` / `CUDAOptions` / `CompilerOptions`，自动构造无冲突的成对 Pass 组合（TileLang `cfg_pass` + `cfg_pass2`、Triton `cfg_opt_extra`、cuTile `cfg_worker_warps`/`cfg_ctas`）。
   - **块内一致 GPU Tile-EMI 等价变异器（`tilefuzz/slices/emi.py`）**：基于块级一致不变量 `(pid * pid + 1) > 0` 向三家 DSL 内核注入运行时不可知死分支与单次循环，在不引入 Warp 内分支发散且保持跨 DSL Twin 语义完全等价的前提下深度压测 CFG/活性分析优化。
   - 通过不动点**合法化（`Slice.legalize`）**自动消解跨旋钮约束，使生成程序“构造即合法”，避免大量无效用例被前端直接拒收。
   - 支持单卡多目标编译，在单一 GPU 宿主机上即可触发 `sm_75`/`sm_80`/`sm_90`/`sm_100`/`sm_120` 以及 AMD `gfx90a`/`gfx942`/`gfx950`/`gfx1100` 的编译与降级路径。

2. **精确构造差分与硬件消毒器双 Oracle（`tilefuzz/slices/runtime.py`、`tilefuzz/oracle.py`、`tilefuzz/sanitizer.py`）**
   - 输入从精确二进网格（$k \cdot 2^{-f}$）或 `special` 切片的精确 IEEE-754 特殊值位型采样，合法化阶段全程跟踪数值域，保证 CPU `float64` 参考实现与 GPU 执行结果**逐位一致（0 ULP）**。
   - 每个测试脚本自动校验输出越界金丝雀（`GUARD = 64`）、重复执行确定性（同一配置连跑 2 次）以及成对启动配置一致性（如不同 `num_warps`、`threads` 或 `opt_level`）。
   - 可选的**选择性 `compute-sanitizer` 二次 Oracle（`--sanitizer-prob`）**对通过功能校验的可执行内核按概率运行 `memcheck`/`synccheck`/`initcheck`/`racecheck`，严格过滤 PyTorch/ATen/CUB/cuBLAS 栈帧，以零误报捕获静默访存越界与数据竞争。
   - 所有测试都在独立 POSIX 进程组子进程中运行，配备私有 `TMPDIR` 与超时强杀清理机制。

3. **反馈驱动调度（`tilefuzz/slices/scheduler.py`、`tilefuzz/slices/bandit.py`）**
   - `--scheduler stads`（默认）：跨切片采用 STADS / Good-Turing 单位时间期望发现率调度，切片内采用 AETG 贪心旋钮对覆盖，并结合 Zest/FairFuzz 稀有度加权对通过测试的底层编译特征种子进行变异。
   - `--scheduler bayesian`：面向稀疏缺陷场景的 Jeffreys 稳定化非平稳折扣经验贝叶斯 Thompson Sampling，在 5 个层级（切片、含 `crossover` 的生成策略、`exec`/`compile_only` 执行模式、目标架构、EMI/编译选项压测模式）上统一优化每 GPU 秒新 bug 发现率，配合空闲方差恢复防饥饿、逆频次二元对+三元核心交互新颖度打分以及对称/跨切片/软核心隔离机制。
   - `--scheduler uniform`：均匀随机采样基线，用于受控消融实验。

4. **闭环分诊、自动最小化、跨 DSL Twin 与分层定位**
   - **旋钮空间最小化（`tilefuzz/slices/minimize.py`）**：逐旋钮 ddmin 缩减失败用例至最小触发核心，并按规范核心签名对静默错算与无诊断崩溃重新分桶。
   - **热加载机制先验（`tilefuzz/slices/mechanisms.py`）**：已确认的 bug 机制可动态折叠重复桶并降低饱和区域的采样占比，无需重启长跑实验。
   - **跨 DSL 语义 Twin（`tilefuzz/slices/twin.py`）**：将缩减后的语义计划在其余已安装 DSL 中重新发射并比对，区分单家 DSL 编译器缺陷与共享底层（`ptxas`/NVVM）或参考实现问题。
   - **自动化分层定位（`tilefuzz/localize/`）**：依次运行编译层隔离探针（`ptxas -O0`、备用 `ptxas`、`TRITON_INTERPRET=1`、`nvcc -G`、TileLang Pass 开关、`tileiras -O0`），保存中间 IR/PTX 产物并生成 `REPORT.md`。

## 快速开始

核心框架与 CPU 单元测试仅依赖 Python 3.10+ 标准库；GPU 端到端测试需安装 PyTorch（CUDA）以及至少一个目标 DSL（`tilelang`、`triton` 或 `cuda-tile`）。

```bash
# 运行纯 CPU 单元测试（覆盖全部 32 个切片 × 所有支持后端）
python3 -B -m unittest discover -s tests -v

# 查看各后端支持的特征切片列表
python3 main.py --backend tilelang --list-slices
python3 main.py --backend triton   --list-slices
python3 main.py --backend cutile   --list-slices

# 导出单个独立测试脚本用于检查（纯 CPU）
python3 main.py --backend triton --slices gemm --dump

# 启动 GPU 模糊测试（推荐开启贝叶斯调度器与选择性 compute-sanitizer 二次校验）
python3 main.py --backend tilelang -n 500 --seed 42 --scheduler bayesian --sanitizer-prob 0.05 -o results
python3 main.py --backend triton   -n 500 --seed 42 --scheduler bayesian --sanitizer-prob 0.05 -o results
python3 main.py --backend cutile   -n 500 --seed 42 --scheduler bayesian --sanitizer-prob 0.05 -o results

# 断点续跑已有实验
python3 main.py --resume results/<campaign_dir> -n 500
```

## 消融与评估开关

```bash
# 调度器对比：uniform vs. stads vs. bayesian
python3 main.py --backend triton -n 1000 --scheduler uniform  -o results_ablation
python3 main.py --backend triton -n 1000 --scheduler stads    -o results_ablation
python3 main.py --backend triton -n 1000 --scheduler bayesian -o results_ablation

# 固定程序结构消融（每个切片固定 K=4 个程序结构，仅变化形状与编译配置）
python3 main.py --backend tilelang -n 1000 --structures 4 -o results_ablation
```

## 离线分析工具

```bash
# 对单个失败记录（或整场实验的全部非噪声桶）做分层定位并生成 REPORT.md 与 IR 转储
python3 -m tools.localize results/<campaign>/failed/<cause>/failed_*.json --out localized/case1
python3 -m tools.localize --campaign results/<campaign> --out localized/<campaign>

# 统计各切片在三家 DSL 间的语义 Twin 匹配率（纯 CPU）
python3 -m tools.dsl_semantics --count 100 --seed 0

# 将手工整理的 known_mechanisms.json 分诊规则转换为热加载生成先验
python3 -m tools.mechanism_priors known_mechanisms.json priors.json
```

## 目录结构

```text
TileFuzz/
├── main.py                      # 命令行入口
├── tilefuzz/
│   ├── cli.py                   # 参数解析与断点续跑默认值继承
│   ├── config.py                # 实验配置数据类
│   ├── program.py               # SliceProgram IR（扁平合法化旋钮赋值）
│   ├── fuzzer.py                # 主循环（调度、最小化、跨 DSL Twin、定位与落盘）
│   ├── oracle.py                # 隔离子进程执行与错误分类
│   ├── sanitizer.py             # 选择性 compute-sanitizer 二次 Oracle（仅归因 DSL 内核）
│   ├── triage.py                # 诊断归一化、分桶与 Good-Turing/Chao1 估计
│   ├── backends/                # 后端适配、报错分类、AST 旋钮检查、CUDA 12 ptxas 兼容垫片
│   ├── slices/                  # 共享切片框架 + 32 个特征切片 + EMI/optspace + STADS/Bayesian 调度器
│   └── localize/                # 编译层探针、归因推断与 REPORT.md 渲染
├── tools/                       # 离线定位、跨 DSL 语义统计与机制先验转换工具
├── docs/                        # 跨 DSL 语义对齐与分层定位说明文档
├── tests/                       # 纯 CPU 单元测试套件（26 个测试）
├── README.md                    # 英文说明文档
├── README_CN.md                 # 中文说明文档（本文件）
├── RESEARCH_OPTIMIZATION_REPORT.md # 6 大科研优化支柱、sm_89 对比评估与新发现 bug 清单
└── POTENTIAL_ISSUES.md          # 工程与方法论潜在问题审计清单
```

关于 6 大科研优化支柱、`sm_89` 受控对比实验与新捕获的编译器缺陷，请参阅 [RESEARCH_OPTIMIZATION_REPORT.md](RESEARCH_OPTIMIZATION_REPORT.md)；关于剩余工程与方法论局限的坦诚评估，请参阅 [POTENTIAL_ISSUES.md](POTENTIAL_ISSUES.md)。
