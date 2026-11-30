# Protenix MTT S5000 单卡严格 FP32 FlagGems 优化阶段归档（2026-11-27）

本目录归档 2026 年 11 月 27 日在摩尔线程 MTT S5000 单卡上完成的 **Protenix 严格 FP32 FlagGems 推理优化（`A4_ALL_ALIGNED`）** 阶段性代码、标量审计数据与实验报告。本次归档**仅包含单卡 `7bca` 严格 FP32 实验成果**，不包含模型权重、原始特征、坐标文件或服务器连接信息，也不修改 FlagGems 默认全局算子分派。

> [!WARNING]
> **重要说明：当前相对 MFU（`85.32%`）存在明显虚高，尚需进一步修复与重测**
> - 本轮实测的 `A4_ALL_ALIGNED` 相对 H100 原生基线提速显著（`76.10 s → 53.18 s`，单卡绝对 MFU 由 `7.44%` 提升至 `10.64%`），但 **`85.32%` 这一相对 MFU 数值偏高、不可直接等同于最终正式验收达标**。
> - **虚高原因**：当前作为分母的 `7bca` H100 原生基线绝对 MFU **仅 `12.48%`**（远低于组内权威口径——赖冠熹 9 模型 111 组合上 H100 原生 FP32 的 **`29.17%`**）。主要因为：(1) `7bca` 是仅 `234` tokens 的短序列单蛋白，平均单次矩阵/注意力调用仅 `1.16 GFLOPs`，H100 严重受限于小矩阵与 kernel launch 开销；(2) 为做严格逐结构对照，分母侧启用了 `SharedRandom`（CPU RNG + H2D 拷贝）、`deterministic=True` 并关闭了原生融合。
> - **下一步修复计划**：切换至组内 H100 集群复现 **赖冠熹 9 模型 111 组合** 原生 FP32 基线（将 H100 绝对 MFU 校准至 `≥ 25%` 真实水位），并以 111 组合替代短单链蛋白，继续针对长序列热点（BMM / Triangle Attention / SDPA）做优化并重新核验真实相对 MFU。

---

## 一、核心单卡实测结果（`7bca`，严格 FP32，`10 cycle / 200 step / 5 sample`）

| 方案 | 三种子热态均值 (`101/203/307`) | 相对 `CONTROL` 加速 | MUSA 绝对 MFU (`29 TFLOPS`) | 相对 MFU（当前低基线 H100 `12.48%`，**虚高**） | 35 结构最大 Kabsch RMSD |
|---|---:|---:|---:|---:|---:|
| H100 原生（当前低基线分母） | `19.64 s` | — | `12.48%`（H100） | `100.00%` | — |
| `CONTROL`（原基线复现） | `76.10 s` | `1.00×` | `7.44%` | `59.62%` | `0.00138 Å` |
| `A4`（Token Linear `32×128×32, 8w`） | `66.74 s` | `1.14×` | `8.48%` | `67.98%` | `0.00012 Å` |
| `A4_PAIRFORMER`（扩展至 Pairformer） | `53.83–54.91 s` | `1.39–1.41×` | `10.31–10.51%` | `82.62–84.28%` | `0.00012–0.00464 Å` |
| **`A4_ALL_ALIGNED`**（全模型对齐 Linear） | **`53.18 s`** | **`1.43×`** | **`10.64%`** | **`85.32%`（待校准分母）** | **`0.00089 Å`** |

- **精度与五项置信度对齐**：严格关闭 TF32（`allow_tf32=False`）、固定冻结权重与共享 CPU 随机流，35/35 结构全部 `< 0.1 Å`；`A4_ALL_ALIGNED` 五项置信度相对 H100 最大绝对差依次为：`pLDDT 1.53e-5`、`gPDE 1.49e-7`、`pTM 2.98e-7`、`ipTM 3.58e-7`、`ranking_score 3.58e-7`。因官方五项置信度统一容差表尚未取回，项目整体仍标为 `COORDINATE_PASS_CONFIDENCE_TOLERANCE_PENDING`。

---

## 二、核心技术改动

1. **消除 S5000 严格 FP32 寄存器溢出（`A4`）**：在 `src/A4_ALL_ALIGNED/token_linear_kernel.py` 中采用 `32×128×32, num_warps=8, num_stages=2, group_m=4`，消除原 `4 warps + BN=128` 下的寄存器溢出问题，单步将 Diffusion Transformer 耗时由 `31.53 s` 降至 `19.41 s`。
2. **全模型对齐 Linear 覆盖（`A4_ALL_ALIGNED`）**：在 `src/A4_ALL_ALIGNED/linear_rhs_layout.py` 中将该 FlagGems `@libentry() @libtuner(...)` 分组核扩展至全模型所有 `m >= 234` 且维度 32 对齐的严格 FP32 Linear（`token_linear_grouped` 命中由 `67,200` 增至 `113,172` 次），Pairformer 耗时再由 `31.49 s` 压降至 `19.87 s`，Confidence Head 由 `1.02 s` 降至 `0.62 s`。
3. **严格执行路径与物理命中审计**：全部候选接入 FlagGems 注册路径并通过 `execution_audit.json` 审计 `output_dtype == torch.float32` 与 LibEntry 物理内核命中。

---

## 三、目录结构

- [S5000_单卡严格FP32实验报告_20261127.md](S5000_单卡严格FP32实验报告_20261127.md)：完整单卡实验报告（含 20 候选筛选表、阶段分解与官方策略算子预检）
- [s5000_20261127_audit_summary.json](s5000_20261127_audit_summary.json)：机器可读标量计时、RMSD 与执行审计汇总
- `src/A4_ALL_ALIGNED/`：冻结源码快照（`token_linear_kernel.py`、`linear_rhs_layout.py`、`lai_triangle_musa.py`、`repository_adapter.py`、`run_repository_candidate.py` 等）
