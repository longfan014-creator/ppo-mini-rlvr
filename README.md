# Mini-RLVR — 单卡 RTX 4060 的迷你 LLM 后训练引擎（GRPO / PPO / Dual-Clip PPO）

**V2 实验结果**　[九组 PPO 奖励消融报告](docs/reward-150-dev/README.md)涵盖三个种子，每组 150 步。三种奖励的开发集平均准确率为 7.55%–8.33%，没有稳定赢家。独立最终集尚未评测。

这是一个面向 8 GB 显存单卡的 PyTorch + Transformers + PEFT 实验项目。支持 Countdown 和本地数值型 GSM8K，提供 GRPO、PPO、Dual-Clip、LoRA 与开发集诊断。

**结论边界**　历史实验改善了数字匹配率，但出现明显的模板集中。128 道开发题中，全部数字相加能答对 8 题，GRPO 答对 8 题，PPO 和 Dual-Clip 各答对 9 题。现有结果无法证明通用算术能力提升、某个算法更强或某项奖励是唯一原因。

新版实验入口为 [countdown_v2.json](configs/countdown_v2.json)。它采用纯正确性奖励、均衡题型、独立 Critic 学习率和小型非线性价值头。这些是待检验的选择。旧配置继续使用原三档奖励和线性价值头。详见 [实验协议和验证记录](docs/V2_EXPERIMENTS.md)、[实现说明](docs/ARCHITECTURE_AND_EXPERIMENTS.md) 和 [历史数据](docs/three_way_comparison.json)。

---

## 核心特性

* **一套引擎统一支持三种策略优化算法（`src/mini_rlvr/algos/losses.py`）**
  * **GRPO**：同题组内标准化相对优势，内置 float32 舍入误差判等（`tied` guard）防假方差，全零方差 rollout 自动跳过不消耗步数也不被 KL 倒拉。
  * **Standard PPO**：带 `LayerNorm` 的线性或非线性 Value Head（默认 `detach_critic_backbone=True`），全有效响应 token 优势标准化，Policy 与 Critic 梯度独立裁剪。
  * **Dual-Clip PPO**：复现腾讯 2019 MOBA 论文（Ye et al., AAAI 2020）负优势双剪裁下界（$c = 3.0$），独立监控 `clipfrac` 与 `dual_clipfrac`。
  * **数值稳健性**：采用 Schulman $k_3$ KL 估计器（$\text{expm1}(\delta) - \delta$），对所有 `log_ratio` 与 KL 差值做 `[-20, 20]` 截断防 `exp` 溢出与 `inf * 0 = NaN`；`old_kl > target_kl` 早停仅终止当前 rollout 剩余 epoch，不中断整体训练。
* **面向 8 GB 显存的 LLM-RL 系统工程（`src/mini_rlvr/models/policy.py`、`train.py`）**
  * **共享基座的 Reference Policy**：通过 `with model.disable_adapter():` 在单份基座权重上计算冻结参考策略 logprob，显存中始终只有一份 bf16 基座。
  * **Qwen2 / Llama 末层隐状态提取**：直接调用底层解码器 `base.model(..., output_hidden_states=False)` + `base.lm_head(hidden)`，避免 `output_hidden_states=True` 保留全部 24 层激活导致 `activation_checkpointing` 失效。
  * **采样与训练对齐**：左填充 RoPE 位置重算（`(attention.cumsum(-1) - 1).clamp_min(0)`）、`response_mask` 保留首个 EOS 屏蔽后续 pad、全 batch 有效 token 总数归一化微批梯度累积、采样期显式关闭 Qwen 默认 `top_p/top_k/temperature/repetition_penalty`。
  * **峰值显存控制**：在 RTX 4060（8 GB）上跑 `Qwen2.5-0.5B-Instruct` + 全线性层 LoRA（`r=16, alpha=32`）+ `rollout_batch_size=32`，峰值显存仅 **1.46 GB allocated / 1.90 GB reserved**。
* **确定性 AST + 有理数 Verifier（`src/mini_rlvr/tasks/countdown.py`）**
  * 严禁 `eval`，基于 Python `ast` 白名单 + `fractions.Fraction` 精确有理数递归求值（如 `8 / (3 - 8 / 3) = 24` 无浮点误差），拦截代码注入、超大指数与非法语法。
  * **历史 shaped 奖励**：合法格式（`+0.1`）→ AST 整数多重集与题目完全匹配（`+0.2`）→ 运算结果精确等于目标（`+1.0`，满分 `1.3`）。

---

## 历史对照实验（Countdown 三数字课程）

三组实验从同一 `Qwen/Qwen2.5-0.5B-Instruct` 权重（revision `7ae55760`）出发，共用 `seed=4060`、全线性层 LoRA（`r=16`）、每批 `4` 题 × `8` 条回答、`max_new_tokens=96`、`epochs_per_rollout=3`、`lr=2e-5`、`kl_beta=0.01`、`target_kl=0.03`，各完成 **150 次优化器更新**，GRPO 和 PPO 分别生成 50,963 和 46,404 个响应 token。在固定 128 题开发集（3 数 / 4 数各 64 题，与训练集严格去重隔离）上贪心评测：

| 模型 / 算法 | 有效更新 / Rollouts | 峰值显存（Alloc / Resv） | 训练期数字匹配率 | 训练期同分组占比（旧奖励反事实） | 开发集 3 数准确率（`bs=32` / `bs=16`） | 开发集全部 128 题（`bs=32` / `bs=16`） | 开发集数字匹配数（`/128`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (`Qwen2.5-0.5B`)** | — | — | — | — | `1/64 (1.6%)` / `3/64 (4.7%)` | `2/128 (1.6%)` / `4/128 (3.1%)` | `26` / `31` |
| **GRPO** | `150` / `52`（跳过 2 批） | `1458 / 1904 MiB` | `85.9%` | `34.6%`（旧 `56.7%`） | `6/64 (9.4%)` / `7/64 (10.9%)` | `8/128 (6.3%)` / `9/128 (7.0%)` | `86` / `82` |
| **Standard PPO** | `150` / `50` | `1458 / 1904 MiB` | `82.0%` | `24.0%`（旧 `49.0%`） | **`8/64 (12.5%)`** / `7/64 (10.9%)` | **`9/128 (7.0%)`** / `8/128 (6.3%)` | **`102`** / `103` |
| **Dual-Clip PPO** | `150` / `50` | `1458 / 1904 MiB` | `82.0%` | `24.0%`（旧 `49.0%`） | **`8/64 (12.5%)`** / `7/64 (10.9%)` | **`9/128 (7.0%)`** / `8/128 (6.3%)` | **`102`** / `103` |

### 重新分析（批大小 32）

| 模型 | 模板数 | 含括号 | 含乘法 | 含除法 | 必须用乘除的题答对数 |
|---|---:|---:|---:|---:|---:|
| Base | 31 | 88 | 86 | 17 | 2/78 |
| GRPO | 6 | 0 | 1 | 0 | 0/78 |
| PPO / Dual-Clip | 10 | 0 | 20 | 0 | 1/78 |

- GRPO 前三种模板占 125/128。固定输出 `a+b-c` 就能答对 8/64 道三数字题。两种批大小下 GRPO 和 PPO 的胜负互换，差距均为一题。
- 同一批回答加数字奖励后，GRPO 同分组占比从 56.7% 降到 34.6%，PPO 从 49% 降到 24%。该统计只说明打分区分度，无法确定另一种奖励训练出的策略。
- 历史 PPO 和 Dual-Clip 的适配器及价值头分别同哈希。额外剪裁未生效，不能据此推断所有概率比率都小于 3。50 步只有 Critic 梯度超过裁剪阈值，这也不能证明 Critic 有效。
- 旧图和旧 JSON 保留原始标注。旧图中的“测试集”已用于开发，不能当作独立最终评测。

![历史三算法对照](assets/three_way_comparison.png)

## 快速开始与复现

### 1. 环境准备

本地已验证 Python 3.12.7、PyTorch 2.6.0+cu124、Transformers 5.27.0、PEFT 0.22.0 和 RTX 4060 Laptop。依赖约束见 [pyproject.toml](pyproject.toml)。训练需要支持 bf16 的 CUDA GPU，CPU 可以执行单元测试。独立新环境先配置与显卡匹配的 CUDA 版 PyTorch，再在仓库根目录执行 `python -m pip install -e ".[test,plot]"`。已配置的环境可直接运行下列命令。

入口默认使用 `.cache/hf` 及 `https://hf-mirror.com`，可通过 `HF_HOME` 和 `HF_ENDPOINT` 覆盖。缓存完整时可设 `HF_HUB_OFFLINE=1`。

### 2. 测试与新版训练

```bash
python -m pytest -q
python scripts/train.py --config configs/countdown_v2.json --out runs/v2
python scripts/eval_compare.py --run runs/v2 --split dev
python scripts/audit_countdown.py runs/v2/eval_compare.json
python scripts/ablate.py reward --out runs/reward-study
```

最后一条默认只打印命令。加入 `--execute` 才启动三种奖励 × 三个种子的训练和开发评测。断点、留出集、GSM8K 文件格式及压力测试见[实验协议](docs/V2_EXPERIMENTS.md)。

### 3. 单组训练与固定开发集评测

```bash
# 10 步快速冒烟测试
python scripts/train.py --config configs/smoke.json --out runs/my-smoke

# 评测 Base vs 微调后模型（固定 128 题开发集）
python scripts/eval_compare.py --run runs/my-smoke

# 启动 TensorBoard 查看训练曲线
tensorboard --logdir runs/my-smoke/tb
```

### 4. 使用历史配置重跑三算法对照实验（GRPO / PPO / Dual-Clip PPO）

PowerShell 示例（Bash 可等价改写循环）：

```powershell
$experiment = 'runs/three-way-replay'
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
