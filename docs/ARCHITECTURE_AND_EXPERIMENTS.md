# Mini-RLVR 架构设计、数值细节与实验复盘

本文档记录 `mini-rlvr` 的算法公式、8 GB 单卡显存工程实践、开发过程中定位并修复的关键 Bug，以及三算法对照实验（GRPO / Standard PPO / Dual-Clip PPO）的完整分析。

---

## 1. 算法与数学公式实现（`src/mini_rlvr/algos/losses.py`）

### 1.1 策略比率与 Dual-Clip PPO

记生成序列中第 $t$ 个有效响应 token 的旧策略对数概率为 $\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$、当前策略对数概率为 $\log \pi_\theta(a_t \mid s_t)$。为防止极端长尾 token 引起 `exp` 上溢以及与 GRPO 中大量零优势相乘产生 `inf * 0 = NaN`，先截断对数比率：

$$\log r_t(\theta) = \operatorname{clip}\Big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t),\; -20,\; 20\Big), \quad r_t(\theta) = \exp(\log r_t(\theta))$$

标准 PPO / GRPO 代理目标：

$$L_t^{\text{CLIP}}(\theta) = \min\Big(r_t(\theta)\hat{A}_t,\; \operatorname{clip}\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t\Big)$$

Dual-Clip PPO（Ye et al., 2019, $c > 1 + \epsilon$，默认 $c = 3.0, \epsilon = 0.2$）在 $\hat{A}_t < 0$ 时引入额外下界，防止策略比率过大时负优势产生破坏性梯度：

$$L_t^{\text{Dual}}(\theta) = \begin{cases} \max\big(L_t^{\text{CLIP}}(\theta),\; c\hat{A}_t\big), & \hat{A}_t < 0 \\ L_t^{\text{CLIP}}(\theta), & \hat{A}_t \ge 0 \end{cases}$$

### 1.2 Schulman $k_3$ KL 估计器与早停边界

参考策略 KL 惩罚采用非负低方差的 Schulman $k_3$ 形式，令 $\delta_t = \operatorname{clip}(\log \pi_{\text{ref}} - \log \pi_\theta, -20, 20)$：

$$\widehat{D}_{\text{KL}}^{(k_3)}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \operatorname{expm1}(\delta_t) - \delta_t = \frac{\pi_{\text{ref}}}{\pi_\theta} - 1 - \log\frac{\pi_{\text{ref}}}{\pi_\theta} \ge 0$$

单次 rollout 多 epoch 复用时的 KL 早停监控的是**当前策略相对采样旧策略的步长** `old_kl` $= \widehat{D}_{\text{KL}}^{(k_3)}(\pi_{\text{old}} \,\|\, \pi_\theta)$，而非相对冻结基座的累计漂移 `kl`：
* 仅当 `old_kl > target_kl` 时丢弃当前梯度并 `break` 当前 rollout 的剩余 epoch；
* 随后立即采集下一批 on-policy rollout 继续训练，避免将“模型相对基座已学到新分布”误判为训练崩溃。

### 1.3 优势估计与 Float32 舍入保护

* **GRPO**：对每道题的 $G$ 条回答做组内总体标准差归一化。由于 `0.1` 等十进制小数在 `float32` 下求均值存在末位舍入误差（会导致全相同奖励的组算出约 `1e-8` 的假方差并被放大成噪声），显式通过 `tied = (groups == groups[:, :1]).all(dim=1, keepdim=True)` 判定全同分组并置零。当整批 `zero_std_group_ratio == 1.0` 时直接跳过 `update()`，既省算力也避免纯 KL 惩罚将权重倒拉回基座。
* **Standard PPO / Dual-Clip PPO**：在稀疏终局奖励设定下对应 $\gamma = \lambda = 1$ 的蒙特卡洛回报 $R_t = R_{\text{final}}$ 与优势 $\hat{A}_t = R_{\text{final}} - V_{\text{old}}(s_t)$，在整批全部有效响应 token 上统一做标准化（同样带 `tied` 零方差保护），避免微批切分引入统计偏差。

---

## 2. 面向 8 GB 单卡的 LLM-RL 工程要点

| 模块 | 常见深坑 | 本项目实现方案 |
| :--- | :--- | :--- |
| **Reference Logprob** | 再加载一份冻结基座模型，显存直接翻倍 | 单份 bf16 基座 + LoRA，用 `with model.disable_adapter():` 零额外显存前向算 `ref_logprobs` |
| **Critic 隐状态提取** | 传 `output_hidden_states=True` 会缓存全部 24 层激活，直接废掉 `activation_checkpointing` | 直接调用 `base.model(..., output_hidden_states=False)` 取 `last_hidden_state[:, -width:]`，只对响应段算 `lm_head` 与 `critic` |
| **Critic 数值尺度** | Qwen2.5 末层 hidden 范数较大，无归一化线性头在 AdamW 下单步过冲并撑爆共享 `grad_norm` | `nn.Sequential(nn.LayerNorm(hidden_size), zero_init Linear)` + `detach_critic_backbone=True` + Policy/Critic 独立 `clip_grad_norm_` |
| **左填充与移位对齐** | 左填充 pad 导致 RoPE 位置偏移，或把 prompt token / 尾部 pad 算进 loss | `positions = (attention.cumsum(-1) - 1).clamp_min(0)`；`inputs = ids[:, :-1]` 预测 `ids[:, -width:]`；`response_mask` 保留首个 EOS 屏蔽后续 pad |
| **On-Policy 采样一致性** | Qwen 默认 `generation_config` 开启 `top_p=0.8, top_k=20, temp=0.7, rep_pen=1.1`，造成隐性 off-policy | 显式覆盖为 `temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0` 且 `lora_dropout=0.0` |
| **微批梯度累积** | 对不等长序列在每个 micro-batch 各自取 `.mean()` 会扭曲长短回答权重 | 先计算全 rollout 有效 token 总数 `count = rollout.mask.sum()`，每个 micro-batch 按 `loss_sum / count` 反传，与整批单次反传数学等价（单测误差 `< 2e-7`） |

---

## 3. 实验迭代过程与三算法深度复盘

### 3.1 迭代诊断轨迹

1. **V1（无思维链 + 仅 `0.1 / 1.1` 两档奖励，10 步冒烟）**：Prompt 范例直接输出 `<answer>...</answer>`，`max_new_tokens=40`，平均回答仅 13 token，4/5 rollout 全同分空转，无准确率提升。
2. **V2（引入 `<think>` 思维链 + 128 题固定评测集，60 步 GRPO）**：3 数题从 `4.7%` 翻倍至 `9.4%`，但对 118 道错题做 AST 归因后发现 **91/118（77%）错在“未严格使用给定数字”**，而两档奖励对“用对数字但算错”和“乱编数字”一视同仁，导致训练中后期 `zero_std_group_ratio` 高达 `70%`。
3. **V3（三档确定性奖励 + 3 数课程 + Critic 修复，150 步三算法对照）**：引入 `used_exact_numbers (+0.2)` 与 Critic `LayerNorm` + 独立梯度裁剪，完成了 GRPO / Standard PPO / Dual-Clip PPO 同预算对照。

### 3.2 三算法对照核心数据（详见 `docs/three_way_comparison.json`）

* **环境与配置**：RTX 4060 Laptop GPU（8 GB）、`Qwen2.5-0.5B-Instruct`、全线性层 LoRA（`r=16, alpha=32`）、`number_count=3`、`steps=150`、`epochs_per_rollout=3`、`prompts_per_rollout=4`、`group_size=8`、`max_new_tokens=96`、`lr=2e-5`、`kl_beta=0.01`、`target_kl=0.03`、`seed=4060`。
* **训练期与测试集表现**：
  * **数字匹配率**：三组训练期均从 ~33% 爬升至 95%+；128 题测试集用对全部给定数字的题数从 Base 的 `26` 跃升至 GRPO 的 `86` 与 PPO/Dual-Clip 的 `102`。
  * **同分组占比反事实对比**：同一批回答上，去掉数字匹配奖励时同分组占比为 `56.7%`（GRPO）和 `49.0%`（PPO），加上后立降至 `34.6%` 与 `24.0%`。
  * **精确准确率（3 数 64 题 / 全部 128 题）**：
    * `batch_size=32`：Base `1/64 (1.6%)` / `2/128` → GRPO `6/64 (9.4%)` / `8/128` → PPO & Dual-Clip `8/64 (12.5%)` / `9/128`。
    * `batch_size=16` 复核：Base `3/64 (4.7%)` / `4/128` → GRPO `7/64 (10.9%)` / `9/128` → PPO & Dual-Clip `7/64 (10.9%)` / `8/128`。

### 3.3 两个值得关注的底层现象

1. **Standard PPO 与 Dual-Clip PPO 轨迹 100% 重合的机理**：
   * 实测全过程 `max_old_kl = 0.00633`、`max_clipfrac = 0.0727`，策略比率始终处于稳定信赖域内，从未触发 $r_t(\theta) > 3.0$（`dual_clip_steps = 0`）。
   * 这与理论严格一致：Dual-Clip 的额外下界专为异步分布式采样的策略滞后（off-policy lag）或极端大步长设计；在同步小步长场景下它自动退化为标准 PPO，无额外偏差。
2. **贪心解码在 `batch_size=32` vs `16` 下的微小波动**：
   * 在 `bfloat16` + SDPA + 左填充下，不同评测批大小改变了单批内最大左填充长度及 GPU 归约顺序，导致极少数 top-1/top-2 logit 几乎打平的 token 发生末位精度翻转，进而影响贪心分支。因此报告同时保留了 `bs=32` 与 `bs=16` 两组完整复测数据以保证透明可审计。

---

## 4. 后续可扩展方向

* **基座规模升级**：当前峰值显存仅 ~1.9 GB / 8 GB，可直接切换 `Qwen/Qwen2.5-1.5B-Instruct` 突破 0.5B 在多步算术验算上的容量瓶颈（当前测试集剩余错题中 93 题已用对数字但算错结果）。
* **Off-Policy 压力消融**：通过增大 `epochs_per_rollout` 或引入滞后 1 批的旧策略样本，显式触发 `dual_clipfrac > 0`，对比 Standard PPO 与 Dual-Clip PPO 在高压 off-policy 下的稳定性差异。
* **GSM8K 接入**：基于 `src/mini_rlvr/tasks/gsm8k.py` 预留接口补齐答案抽取与符号归一化 Verifier，即可无缝复用整套训练与评测链路。
