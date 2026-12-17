# Mini-RLVR — 单卡 RTX 4060 的迷你 LLM 后训练引擎（GRPO / PPO / Dual-Clip PPO）

面向消费级 **8 GB 显存单卡（RTX 4060 Laptop GPU）** 打造的轻量化可验证奖励强化学习（**RLVR**, Reinforcement Learning with Verifiable Rewards）引擎。基于纯 PyTorch + HuggingFace `transformers` + `peft`，从零实现了统一的 **GRPO / Standard PPO / Dual-Clip PPO** 后训练闭环，并在 **Countdown 算术推理** 任务上完成了控制变量的同预算三算法对照实验。

> 完整数学推导、8 GB 显存工程细节与实验深度复盘见 [docs/ARCHITECTURE_AND_EXPERIMENTS.md](docs/ARCHITECTURE_AND_EXPERIMENTS.md)，原始聚合实验数据见 [docs/three_way_comparison.json](docs/three_way_comparison.json)。

![Countdown 三数字课程三算法对照](assets/three_way_comparison.png)

---

## 核心特性

* **一套引擎统一支持三种策略优化算法（`src/mini_rlvr/algos/losses.py`）**
  * **GRPO**：同题组内标准化相对优势，内置 float32 舍入误差判等（`tied` guard）防假方差，全零方差 rollout 自动跳过不消耗步数也不被 KL 倒拉。
  * **Standard PPO**：带 `LayerNorm` 的独立线性 Value Head（默认 `detach_critic_backbone=True`），全有效响应 token 优势标准化，Policy 与 Critic 梯度独立裁剪。
  * **Dual-Clip PPO**：复现腾讯 2019 MOBA 论文（Ye et al., AAAI 2020）负优势双剪裁下界（$c = 3.0$），独立监控 `clipfrac` 与 `dual_clipfrac`。
  * **数值稳健性**：采用 Schulman $k_3$ KL 估计器（$\text{expm1}(\delta) - \delta$），对所有 `log_ratio` 与 KL 差值做 `[-20, 20]` 截断防 `exp` 溢出与 `inf * 0 = NaN`；`old_kl > target_kl` 早停仅终止当前 rollout 剩余 epoch，不中断整体训练。
* **面向 8 GB 显存的 LLM-RL 系统工程（`src/mini_rlvr/models/policy.py`、`train.py`）**
  * **零额外显存 Reference Policy**：通过 `with model.disable_adapter():` 在单份基座权重上计算冻结参考策略 logprob，显存中始终只有一份 bf16 基座。
  * **无泄漏最后一层隐状态提取**：直接调用底层解码器 `base.model(..., output_hidden_states=False)` + `base.lm_head(hidden)`，避免 `output_hidden_states=True` 保留全部 24 层激活导致 `activation_checkpointing` 失效。
  * **严格 On-Policy 对齐**：左填充 RoPE 位置重算（`(attention.cumsum(-1) - 1).clamp_min(0)`）、`response_mask` 保留首个 EOS 屏蔽后续 pad、全 batch 有效 token 总数归一化微批梯度累积、采样期显式关闭 Qwen 默认 `top_p/top_k/temperature/repetition_penalty`。
  * **峰值显存控制**：在 RTX 4060（8 GB）上跑 `Qwen2.5-0.5B-Instruct` + 全线性层 LoRA（`r=16, alpha=32`）+ `rollout_batch_size=32`，峰值显存仅 **1.46 GB allocated / 1.90 GB reserved**。
* **确定性 AST + 有理数 Verifier（`src/mini_rlvr/tasks/countdown.py`）**
  * 严禁 `eval`，基于 Python `ast` 白名单 + `fractions.Fraction` 精确有理数递归求值（如 `8 / (3 - 8 / 3) = 24` 无浮点误差），拦截代码注入、超大指数与非法语法。
  * **三档确定性奖励阶梯**：合法格式（`+0.1`）→ AST 整数多重集与题目完全匹配（`+0.2`）→ 运算结果精确等于目标（`+1.0`，满分 `1.3`）。

---

## 三算法控制变量对照实验（Countdown 3 数课程）

三组实验从同一 `Qwen/Qwen2.5-0.5B-Instruct` 权重（revision `7ae55760`）出发，共用 `seed=4060`、全线性层 LoRA（`r=16`）、每批 `4` 题 × `8` 条回答、`max_new_tokens=96`、`epochs_per_rollout=3`、`lr=2e-5`、`kl_beta=0.01`、`target_kl=0.03`，共同预算为 **150 次有效更新**，在固定 128 题评测集（3 数 / 4 数各 64 题，与训练集严格去重隔离）上贪心评测：

| 模型 / 算法 | 有效更新 / Rollouts | 峰值显存（Alloc / Resv） | 训练期数字匹配率 | 训练期同分组占比（旧奖励反事实） | 测试集 3 数准确率（`bs=32` / `bs=16`） | 测试集全部 128 题（`bs=32` / `bs=16`） | 测试集数字匹配数（`/128`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (`Qwen2.5-0.5B`)** | — | — | — | — | `1/64 (1.6%)` / `3/64 (4.7%)` | `2/128 (1.6%)` / `4/128 (3.1%)` | `26` / `31` |
| **GRPO** | `150` / `52`（跳过 2 批） | `1458 / 1904 MiB` | `85.9%` | `34.6%`（旧 `56.7%`） | `6/64 (9.4%)` / `7/64 (10.9%)` | `8/128 (6.3%)` / `9/128 (7.0%)` | `86` / `82` |
| **Standard PPO** | `150` / `50` | `1458 / 1904 MiB` | `82.0%` | `24.0%`（旧 `49.0%`） | **`8/64 (12.5%)`** / `7/64 (10.9%)` | **`9/128 (7.0%)`** / `8/128 (6.3%)` | **`102`** / `103` |
| **Dual-Clip PPO** | `150` / `50` | `1458 / 1904 MiB` | `82.0%` | `24.0%`（旧 `49.0%`） | **`8/64 (12.5%)`** / `7/64 (10.9%)` | **`9/128 (7.0%)`** / `8/128 (6.3%)` | **`102`** / `103` |

### 关键实验结论

1. **数字多重集奖励显著缓解稀疏梯度**：在完全相同的采样回答上做反事实复算，引入 `used_exact_numbers (+0.2)` 后同分组占比从 `56.7% → 34.6%`（GRPO）与 `49.0% → 24.0%`（PPO）；测试集“用错数字”错误从 Base 的 **96 题**降至 PPO 的 **26 题**。
2. **同步 On-Policy 下 Dual-Clip 严格退化为 Standard PPO**：全过程 `max_old_kl = 0.0063`、`max_clipfrac = 7.27%`，策略比率从未触及 $c = 3.0$（`dual_clip_steps = 0`），因此 Standard PPO 与 Dual-Clip PPO 在 128 题测试集上给出 128/128 完全一致的轨迹——从实证侧面印证了 Ye et al. (2019) 中 Dual-Clip 主要在异步分布式 / 高 off-policy 滞后场景下生效。
3. **Policy 与 Critic 梯度解耦裁剪有效保护策略更新**：150 步中有 `50` 步出现 Critic 梯度范数超过 `1.0` 而 Policy 未超标，独立裁剪防止了 Critic 波动误伤策略 LoRA 步长。

---

## 项目结构

```text
.
├── assets/
│   └── three_way_comparison.png        # 三算法对照汇总曲线与测试集结果图
├── configs/
│   ├── smoke.json                      # 快速 10 步显存/链路冒烟配置
│   ├── grpo_countdown_4060.json        # 3/4 数混合长生成正式配置（max_new_tokens=256）
│   ├── countdown_3num_4060.json        # 三数字课程三算法对照配置（150 步）
│   └── countdown_test.json             # 128 题固定评测集（3 数 / 4 数各 64 题）
├── docs/
│   ├── ARCHITECTURE_AND_EXPERIMENTS.md # 算法公式、系统工程与实验复盘详解
│   └── three_way_comparison.json       # 三算法对照完整结构化指标数据
├── scripts/
│   ├── train.py                        # 统一训练入口（支持 --method grpo/ppo/dual_clip）
│   ├── eval_compare.py                 # 固定测试集 Base vs LoRA 配对贪心评测
│   └── plot_compare.py                 # 三组实验一致性审计与绘图脚本
├── src/mini_rlvr/
│   ├── config.py                       # Config 数据类、校验与 HuggingFace 缓存/镜像初始化
│   ├── train.py                        # Rollout、快照、微批累积更新、KL 早停与日志记录
│   ├── algos/losses.py                 # GRPO 组优势、PPO 目标、Dual-Clip PPO、Schulman k3
│   ├── models/
│   │   ├── policy.py                   # Qwen2.5 + LoRA 加载、分块生成、零拷贝 ref_logprob
│   │   └── tokens.py                   # response_mask 与移位 token_logprobs
│   ├── tasks/
│   │   ├── countdown.py                # Countdown 题目生成器、提示词与 AST+Fraction Verifier
│   │   └── gsm8k.py                    # GSM8K 预留任务接口
│   └── eval/compare.py                 # 配对评测核心逻辑
├── tests/                              # 40 项单元测试（Verifier、Loss、对齐、梯度累积、分块采样）
├── pyproject.toml
└── README.md
```

---

## 快速开始与复现

### 1. 环境准备

需要 Python >= 3.11 与支持 `bfloat16` 的 CUDA GPU（如 RTX 30/40 系列）：

```bash
pip install torch transformers peft tensorboard pytest
# 如需生成对照图
pip install matplotlib numpy
```

国内环境可通过环境变量使用 HuggingFace 镜像（代码内部已默认设置 `HF_ENDPOINT=https://hf-mirror.com`，模型缓存到 `.cache/hf`；已有完整本地缓存后可设 `HF_HUB_OFFLINE=1` 离线运行）。

### 2. 运行全部单元测试（40 项）

```bash
python -m pytest -q
```

### 3. 单组训练与固定测试集评测

```bash
# 10 步快速冒烟测试
python scripts/train.py --config configs/smoke.json --out runs/my-smoke

# 评测 Base vs 微调后模型（固定 128 题测试集）
python scripts/eval_compare.py --run runs/my-smoke

# 启动 TensorBoard 查看训练曲线
tensorboard --logdir runs/my-smoke/tb
```

### 4. 复现三数字课程三算法对照实验（GRPO / PPO / Dual-Clip PPO）

PowerShell 示例（Bash 可等价改写循环）：

```powershell
$experiment = 'runs/three-way'
foreach ($method in @('grpo', 'ppo', 'dual_clip')) {
    python scripts/train.py --config configs/countdown_3num_4060.json --method $method --out "$experiment/$method"
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $method" }
}
foreach ($method in @('grpo', 'ppo', 'dual_clip')) {
    python scripts/eval_compare.py --run "$experiment/$method"
    python scripts/eval_compare.py --run "$experiment/$method" --batch-size 16 --out "$experiment/$method/eval_bs16.json"
}
python scripts/plot_compare.py --runs $experiment
```

---

## 参考文献

* John Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347 (2017)
* Deheng Ye et al., *Mastering Complex Control in MOBA Games with Deep Reinforcement Learning*, AAAI 2020 / arXiv:1912.09729 (Dual-Clip PPO)
* Zhihong Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, arXiv:2402.03300 (GRPO)
* John Schulman, *Approximating KL Divergence*, http://joschu.net/blog/kl-approx.html ($k_3$ estimator)
