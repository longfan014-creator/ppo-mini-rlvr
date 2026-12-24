# Mini-RLVR 实验与验证记录

## 已执行的短程验证

使用本机缓存的 Qwen2.5-0.5B-Instruct，在 RTX 4060 Laptop 上离线执行。三组均为 V2 PPO、种子 4060、6 次更新、每批保存断点、开发集贪心批大小 32。三次评测的 Base 回答逐条一致。每一组的奖励均已从训练期原文重新计算，未发现与两个留出集合直接重叠的训练题。

| 奖励模式 | 采样批数 | 响应 token | 开发集正确数 | 必须乘除 | 模板数 | 前三模板占比 |
|---|---:|---:|---:|---:|---:|---:|
| Base | — | — | 2/128 | 2/78 | 31 | 54.7% |
| shaped | 2 | 2173 | 3/128 | 3/78 | 25 | 60.9% |
| format | 2 | 2196 | 2/128 | 2/78 | 25 | 62.5% |
| exact | 5 | 5578 | 2/128 | 2/78 | 24 | 52.3% |

这是训练和评测链路检查。样本少、采样成本不同，不能据此推断哪种奖励更有效或模板坍缩已经消失。三组开发评测分别保存在本机 runs 目录的 v2-dev6-shaped、v2-dev6-format、v2-exact-resumed 子目录。

- 初次 exact 压力试跑 v2-check-dual 的前三步梯度全为零，暴露出零信号批计步问题。修复后 v2-exact-check 跳过前三批，第 4 批才完成 3 次更新。随后从断点续训到 6 步，第 5 批执行开发集验证。与不间断的 v2-exact-continuous 相比，LoRA、Critic、rollouts.jsonl 三项逐字节一致。第 5 批更新前的 Critic MSE 为 0.02625，同批均值预测为 0.02585，尚未体现价值判别优势。
- 单独的 v2-stress-dual 采用下文 stress 参数，种子 4060。在第 2 步，最大概率比率 24.05，负优势最大比率 2.87，约 1.43% 的有效 token 触发额外剪裁。其后一次 KL 早停，换批后完成第 3 步。此结果证明额外分支能生效，未验证其相对收益。
- 后续已完成[三种奖励 × 三个种子 × 150 步消融](reward-150-dev/README.md)，未在新最终集上推理。历史 150 步配置、六步验证和压力测试分开记录。

## 目标和数据

检验三个问题。移除数字匹配奖励能否降低模板集中并改善必须使用乘除的题？均衡采样能否改善这些题，同时保持整体准确率？在同样的有效 token 上，价值头能否比常数预测更好？如果只增加模板数量、只改善格式或只减少同分组，均不能判定推理能力提升。

- Countdown 由本项目的 Python 生成器构造，无外部题库依赖。题目按排序后的数字多重集和目标去重。开发集沿用 `configs/countdown_test.json` 的 128 题。历史奖励设计参考过它的错题。
- 新的 `configs/countdown_final.json` 固定 256 题，三数和四数各 128 题。使用独立随机种子 129701，先三数再四数，最后洗牌。排除开发集、本地已留存的历史训练题、提示例题、单测示例 1/2/3→6，以及种子 4060 在混合、三数和四数生成器各自前 350 次的题。排除已见题会改变分布，不能把新旧集合直接视作同难度。没有核查基座预训练污染。
- 训练同时过滤两个集合。每次运行将内容摘要写入 `splits.json`。最终评测要求有对应摘要，旧模型只允许通过常规入口评测开发集。训练期验证与消融脚本只用开发集。选定训练和评测方案后才使用 `python scripts/eval_compare.py --run runs/v2 --split final`。若根据最终集结果继续改模型，后续需另留新题。
- `difficulty` 先检查数字和，再枚举 ± 号。正目标下，任意纯加减表达式都可化为带符号的和。两种检查均失败的可解题必须用乘除。开发集三类题数为 8、42、78。固定全加法得 8/128，三数字按输入顺序做 a+b−c 得 8/64，利用目标搜索正负号可解 50/128。搜索使用额外计算，单列为参照。

## 训练与消融

新版配置使用 Qwen2.5-0.5B-Instruct 固定 revision、三数字题、4 题 × 8 回答、最长 96 token、每批 3 次更新、策略学习率 2e−5。均衡采样在每批交替选取可用加减求解和必须使用乘除的题，不根据模型答案中的运算符给分。PPO 默认使用独立学习率 1e−4 和 LayerNorm → Linear(128) → SiLU → Linear(1)，最后一层零初始化。保留原线性头作为对照。

三种奖励均要求最终表达式严格使用给定数字并精确命中才算正确。训练主指标是正确数，评测汇总同时报告乘除必需题的正确数、两种数字长度、模板分布和配对得失。

| 模式 | 正确 | 合法格式 | 数字匹配 |
|---|---:|---:|---:|
| exact | +1 | 0 | 0 |
| format | +1 | +0.1 | 0 |
| shaped | +1 | +0.1 | +0.2 |

比较 shaped 与 format 可单独检验 +0.2 的影响。直接比较旧 150 步结果和 V2 会同时改变多项因素。模板数统计提取首个完整答案，去空白并将每串数字替换为 N，缺失统一计作 MISSING。模板统计包含格式不合法的回答。trace 仅检查 think 标签内按逗号、分号或换行分隔的完整二元整数等式。最后一条等式右端偏离目标也可能只是中间步骤。两种标记都不参与奖励。

在仓库根目录执行。默认预览命令，确认计算预算后给所选命令加 `--execute`，每次使用新的输出目录。

```bash
python scripts/ablate.py reward --out runs/reward-study
python scripts/ablate.py sampling --out runs/sampling-study
python scripts/ablate.py critic --out runs/critic-study
python scripts/ablate.py method --out runs/method-study
python scripts/ablate.py stress --out runs/stress-study
```

- 默认种子 4060、4061、4062，按同一随机种子配对，评测批大小固定 32。通过 `--seeds 4060 --steps 6` 可做短跑。正式对照默认每组 150 次优化器更新，压力测试默认 3 步。批大小 16 的复核另存为 `--batch-size 16 --out runs/v2/eval_bs16.json`。
- reward 只改变奖励。sampling 只切换均衡采样。critic 先将线性头学习率从 2e−5 改至 1e−4，再切换非线性头。method 对比三算法。stress 对比 PPO 与 Dual-Clip，采用 shaped、策略学习率 2e−4、KL 早停阈值 0.25、c=1.21，仅检查额外剪裁的行为。
- 汇总文件 `comparison.json` 提供跨种子均值与样本标准差。每个种子的命令、结果或退出状态写入 `attempts.jsonl`。有失败时不做总体汇总。配对 McNemar 只衡量指定模型在同一批题上的差异，不能替代跨种子复现。同步报告 rollout 数、实际响应 token 和耗时，更新次数相同并不保证采样成本相同。
- 每批记录更新前 Critic MSE、零预测 MSE、当前批有效 token 的均值预测 MSE、R² 和解释方差。常数均值用到了当批标签，仅是诊断参照。回报方差过小时不报告两个比例。统计时使用 `rollouts.jsonl` 每批一行，避免重复计入多个 epoch。
- `metrics.jsonl` 的 max_ratio 和 max_negative_adv_ratio 是 log-ratio 限幅后所有或仅负优势 token 的最大比率，无负优势时后者记 0。dual_clipfrac 只计额外下界实际改变目标的位置。KL 早停被拒绝的更新不进入成功步数。

## 中断、恢复和数据记录

V2 每 5 批原子替换最新 `checkpoint.pt`，每 10 批在开发集贪心验证，间隔设 0 可关闭。连续 15 批无更新或累计 100 批未达到目标时保存状态，以非零退出码结束。GRPO 同分批与初始 PPO 同时满足零奖励、零预测、旧策略和参考策略相同的批会跳过。重复在首次更新时触发 KL 早停也计入连续停滞。达到上限后续跑需提高相应上限。旧配置默认连续上限 20 批。

```bash
python scripts/train.py --resume runs/v2/checkpoint.pt --out runs/v2-continued --steps 150 --max-rollouts 150 --max-stalled-rollouts 25
```

保留原目录里的配置、断点和三个 JSONL 日志。恢复到全新目录，只复制已提交的日志前缀，TensorBoard 从新段开始。恢复点位于完整采样批结束处，不保存半个 epoch。新批按 seed 加批次编号重新固定 PyTorch 随机种子，另恢复 Python 题目生成状态、可训练参数、价值头、AdamW 及计数器。用非整批的步数主动结束后再延长训练会从新批开始。持久化回答、奖励和长度可离线复核，数据保留在本地忽略的 runs 目录。

## 模型与本地 GSM8K

Qwen2 和 Llama 普通输出头使用末层快速路径。其他模型调用完整因果语言模型前向，以保留专用 logits 变换。有 Critic 时读取最后一层隐状态，显存可能增大。模型仍需支持聊天模板、位置参数、PEFT、SDPA 和当前 Transformers 的激活检查点接口，未经逐架构验证。

本地 GSM8K 需要自行具备使用权的数据。把三个互不重叠的 UTF-8 文件 `train.jsonl`、`dev.jsonl` 和 `final.jsonl` 放在同一目录。每行仅包含 question 和 answer，例如 `{"question":"How many is 2 plus 3?","answer":"2 + 3 = 5 #### 5"}`。支持普通数字、小数、千位分隔符和标准 #### 结尾。按大小写及空白归一后的问题去重，不做语义去重。训练日志包含样本和标签，请按数据许可保存。

复制 V2 配置到新的本地配置，把 task 改为 gsm8k，设置 data_dir 为数据目录（相对仓库根目录或绝对路径），number_count 为 null、balanced 为 false、reward_mode 为 exact。模型仅看到问题和答案格式提示。沿用 train.py 与 eval_compare.py，Countdown 分析与绘图脚本不适用。没有下载 GSM8K 或对真实数据集跑训练。
