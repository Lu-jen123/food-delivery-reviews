# 报告素材笔记（只是素材，不是报告正文）

这个文件随项目进展持续补充。报告由 Jennie 自己写；这里只记事实、数字、出处和过程中的经历。
最后更新：2026-12-18（DistilBERT v2 之后）

---

## 1. 研究问题（来自 proposal）

- 外卖 App 用户为什么差评？DoorDash / Uber Eats / Grubhub 的投诉类型有什么不同？随时间、随版本如何变化？
- 方法：把评论文本映射到投诉类别（多标签分类），再用最好的模型给全部评论打标签做分析。

## 2. 数据

- 来源：Google Play 公开评论（美国、英文），三个 App：
  - DoorDash `com.dd.doordash`，Uber Eats `com.ubercab.eats`，Grubhub `com.grubhub.android`
- 工具：google-play-scraper（Python 包），https://github.com/JoMingyu/google-play-scraper
- 爬取日期：2026-12-18（Jennie 在自己的 Mac 上跑的 `uv run scrape --per-app 6000`）
- 字段：评论文本、星级、日期、点赞数、App 版本号
- 清洗（`data.py`）：去掉少于 4 个词的评论、重复 review_id、同一 App 下文本完全相同的评论（刷评）
- 清洗后共 **14,356 条**：DoorDash 4,583 / Grubhub 5,188 / Uber Eats 4,585
- 星级分布：1 星 56%，2 星 8%，3 星 7%，4 星 5%，5 星 24%
- **局限：Google Play 只返回最近的评论**。DoorDash 和 Uber Eats 每天评论多，6000 条只覆盖 2026-10 下旬到 12-17；Grubhub 评论少，覆盖 2025-08 到 2026-12。所以跨 App 的时间趋势只能比较 10/25 之后的共同时间窗口。
- 因为重新爬会得到不同的数据，清洗后的语料 `data/processed/reviews.csv` 提交进了 git，保证可复现
- 12% 的评论没有版本号

## 3. 类别与标注

- 6 个类别（多标签，一条评论可以有多个类别或一个都没有）：
  delivery（配送）、order_accuracy（订单错漏）、food_quality（食物质量）、fees_pricing（费用价格）、customer_service（客服）、app_issues（App 故障）
- 标注指南：`docs/labeling_guide.md`，含 7 条边界规则（例如：退款被拒算 customer_service；扣了钱但下单失败算 app_issues + fees_pricing；餐厅选择少/配送范围不算任何类；笼统骂人不算）
- 抽样（`data.py`）：金标准与训练集互不重叠；按星级分层，低星多抽（1–2 星 70%，3 星 15%，4–5 星 15%），三家 App 各占三分之一
- **训练标签**：2,001 条，由 Claude（LLM）标注，详见第 6 节和 `docs/llm_labels_provenance.md`
  - 标签比例：delivery 32%、customer_service 29%、fees_pricing 26%、app_issues 22%、order_accuracy 12%、food_quality 10%；20% 没有标签
- **金标准**：153 条，Jennie 本人用 `uv run label-gold` 手工标注，标注时没有看 LLM 标签
  - 标签数：delivery 54、customer_service 46、fees_pricing 36、app_issues 30、order_accuracy 15、food_quality 11；31 条没有标签
- Jennie 标注时遇到的判断问题：
  - 司机相关问题（司机态度、偷餐、找不到地址）都并入了 delivery；以后可以考虑单独拆一个“司机”类别（future work）
  - App 里的广告、推送算 app_issues
  - 抱怨餐厅选择少的评论不打标签

## 4. 模型

1. **TF-IDF + 逻辑回归**（`baseline.py`）：单词和双词 n-gram，每类一个逻辑回归（one-vs-rest），class_weight="balanced"，C=4（在验证集上扫了 0.5–16：0.707–0.738）
2. **DistilBERT 微调**（`transformer.py`）：自己写的 PyTorch 训练循环；最长 128 个 token；BCE-with-logits；AdamW，学习率 3e-5，10% warmup 后线性衰减；4 个 epoch，按验证集 macro-F1 选最好的 epoch；每类单独调阈值
   - 对比实验：冻结编码器只训练分类头（lr 1e-3，6 epoch）
3. **零样本 LLM**：Claude Opus 5.5，同一套标注提示词，不给例子

- 评估：固定的 80/20 训练/验证划分（1,600 / 401 条，标签来自 Claude）+ 153 条金标准（人工标签）。主指标 macro-F1，也报告每类 F1、micro-F1、完全匹配率

## 5. 结果（目前为止）

金标准 = Jennie 的 153 条人工标签；“调阈值”= 每类阈值在验证集上选，再用到金标准上（不是在金标准上调的）

| 模型 | 训练条数 | 验证集 macro-F1 | 金标准 macro-F1 | 金标准（调阈值） |
|---|---|---|---|---|
| TF-IDF | 200 | 0.557 | 0.540 | — |
| TF-IDF | 400 | 0.622 | 0.651 | — |
| TF-IDF | 800 | 0.692 | 0.641 | — |
| TF-IDF | 1600 | 0.737 | 0.699 | — |
| DistilBERT v1 | 200 | 0.092 | 0.107 | 0.383 |
| DistilBERT v1 | 400 | 0.218 | 0.207 | 0.432 |
| DistilBERT v1 | 800 | 0.491 | 0.465 | 0.614 |
| DistilBERT v1 | 1600 | 0.723 | 0.683 | 0.727 |
| DistilBERT v1 冻结编码器 | 1600 | 0.517 | 0.476 | 0.581 |
| DistilBERT v2 | 200 | 0.651 | 0.655 | 0.638 |
| DistilBERT v2 | 400 | 0.734 | 0.710 | 0.723 |
| DistilBERT v2 | 800 | 0.794 | 0.733 | 0.734 |
| DistilBERT v2 | 1600 | 0.850 | **0.789** | 0.783 |
| 零样本 Claude | 0 | — | **0.846** | — |

- 每类 F1（金标准）：
  - TF-IDF：delivery 0.80、fees_pricing 0.83、customer_service 0.81、app_issues 0.70、food_quality 0.58、order_accuracy 0.47
  - DistilBERT v2（阈值 0.5）：delivery 0.88、customer_service 0.88、fees_pricing 0.84、food_quality 0.73、order_accuracy 0.72、app_issues 0.69
  - DistilBERT v1（调阈值）：delivery 0.81、fees_pricing 0.83、customer_service 0.84、app_issues 0.67、food_quality 0.67、order_accuracy 0.55
  - 零样本 Claude：delivery 0.91、customer_service 0.89、fees_pricing 0.86、app_issues 0.84、order_accuracy 0.83、food_quality 0.75
- Claude 与 Jennie 的一致性（Cohen's kappa）：delivery 0.87、customer_service 0.84、order_accuracy 0.81、fees_pricing 0.81、app_issues 0.80、food_quality 0.73
  - 意义：训练标签用的是同一个提示词，所以这也是“LLM 训练标签质量”的估计
- 153 条里有 35 条 Claude 和 Jennie 的标签不完全一致，列表在 `results/zero_shot_claude_disagreements.csv`
  - Jennie 复查后决定**金标准保持不变**
  - 其中约 5 条按她自己的规则看像是人工失误：
    - “everything was cold” 和披萨被打翻的评论漏标了 food_quality
    - “Double Dash Trash” 标成了 order_accuracy，按规则应是 food_quality
    - “took forever to figure out” 没打标签，而类似的 “not easy to use” 标了 app_issues
    - “app sucks... not getting money back” 漏了 delivery / customer_service
  - 其余约 30 条是真正的判断差异（边界情况），不是谁错了
  - 意义：金标准本身有少量标注噪声，所以模型和人工之间的差距有一部分来自噪声，而不全是模型的错；单人标注、没有第二个标注者来算人与人之间的一致性，也是一个局限
  - 分歧多的类别：Jennie 有而 Claude 没有：app_issues 7、fees_pricing 6、delivery 6、customer_service 6；Claude 有而 Jennie 没有：food_quality 4、customer_service 4、fees_pricing 4

**DistilBERT 第一轮（v1）的观察——迭代过程的素材：**
- 4 个 epoch，lr 3e-5，batch 16，在 Jennie 的 Mac（Apple GPU）上每个 epoch 约 30 秒
- 完整数据时 DistilBERT（0.683 / 调阈值 0.727）只和 TF-IDF（0.699）差不多
- 小数据时崩溃：200 条只有 0.107。原因：200 条 / batch 16 = 13 步一个 epoch，4 个 epoch 只更新 52 次；模型几乎学不到东西，概率都低于 0.5，于是几乎什么都不预测（调阈值后回到 0.383）
- 证据：验证集 F1 在最后一个 epoch 还在上升（0.33 → 0.60 → 0.70 → 0.72），说明训练不够
- 调阈值帮助很大（0.683 → 0.727），稀有类别的最佳阈值只有 0.25–0.35，说明模型对稀有类别信心偏低（类别不平衡）
- 冻结编码器只有 0.476：只训练最后一层远远不够，提升主要来自微调 transformer 本身
- 学习曲线对比：TF-IDF 在小数据上明显更好；DistilBERT 需要更多数据/更多训练步数
- v2 的改动（`experiments.py` 里的 V2）：最多 10 个 epoch + early stopping（3 个 epoch 没提升就停）、lr 5e-5、至少 500 次更新、BCE 的 pos_weight（稀有类别正例权重 = sqrt(负例/正例)）

**DistilBERT 第二轮（v2）的结果：**
- 金标准 macro-F1 从 0.683 → **0.789**，明显超过 TF-IDF（0.699），离零样本 Claude（0.846）还差 0.06
- 小数据的崩溃修好了：200 条 0.107 → 0.655，400 条 0.207 → 0.710，800 条 0.465 → 0.733
- v2 学习曲线（金标准）：0.655 / 0.710 / 0.733 / 0.789 —— 400 条起就超过 TF-IDF，1600 条还在上升 → 更多 LLM 标签可能还有帮助
- 完整数据的训练过程：验证 F1 每个 epoch 0.62 → 0.75 → 0.80 → … → 0.85，第 9–10 个 epoch 才趋平（证明 v1 的 4 个 epoch 不够）
- 200 条时早停在第 22 个 epoch（为了凑够 500 次更新，最多允许 39 个 epoch）
- v2 用 pos_weight 后，阈值调优不再有帮助（0.789 vs 0.783）：类别不平衡的问题已经在损失函数里处理了
- 最大的提升在稀有类别：order_accuracy 0.33 → 0.72，food_quality 0.70 → 0.73（v1 阈值 0.5 对比 v2）
- 每个 epoch 在 Mac GPU 上约 30 秒，完整训练约 5 分钟
- 仍然存在的差距：DistilBERT 学的是 Claude 的标签，所以上限大致就是 Claude 自己的水平（0.846）；它和 Claude 的差距来自模型容量和训练数据量

- 成本对比思路：零样本 LLM 最准，但每条评论都要调用一次大模型；微调后的小模型可以在本地免费、快速地给 14k 条评论打标签（Mac 上几十秒）

## 6. 全量分析（DistilBERT v2 预测，最终版本）

- 提到各类投诉的评论比例（全部 14,356 条）：
  - delivery：Grubhub 40%，Uber Eats 30%，DoorDash 26%
  - customer_service：Uber Eats 32%，Grubhub 27%，DoorDash 26%
  - fees_pricing：Uber Eats 27%，DoorDash 24%，Grubhub 16%
  - app_issues：Grubhub 17%，DoorDash 15%，Uber Eats 14%
  - order_accuracy：DoorDash 10%，Uber Eats 8%，Grubhub 7%
  - food_quality：Grubhub 9%，Uber Eats 8%，DoorDash 6%
- 只看 1–2 星评论：
  - Grubhub 54% 提到配送（另两家 36–39%）
  - 费用：Uber Eats 33%、DoorDash 32%，Grubhub 只有 19%
  - 客服：三家都在 40–45%，是差评里最常见的问题之一
- 三种模型（TF-IDF、DistilBERT v1、v2）给出的结论方向一致：Grubhub 配送问题最多、Uber Eats 和 DoorDash 费用问题多于 Grubhub、Uber Eats 客服问题最多 → 结论比较稳健
- 版本异常（z ≥ 2）：Grubhub 2026.36（43%）、2026.25（40%）、2026.26（38%）、2026.37（38%）、2026.27（32%）的 app_issues 远高于平时（约 17%）。三个模型都发现了这几个版本
  - 注意多重比较：检验了很多版本 × 类别，z ≥ 2 里会有一些假阳性
  - DoorDash 和 Uber Eats 没有明显的版本异常（每个版本的评论数也少，覆盖时间只有两个月）
- 每周趋势（10/25–12/17）：DoorDash 和 Uber Eats 很平稳（各类的每周最高与最低只差 3–7 个百分点）；Grubhub 每周样本少（约 50 条），波动大（例如客服 18%–46%），不宜解读
- 注意：67–73% 的评论被预测为至少有一个投诉，但 24% 的评论是 5 星 → 比例要当作相对比较，而不是绝对数
- 图：`results/figures/complaint_share_by_app.png`、`results/figures/weekly_trend.png`

## 7. 使用 coding agent（Claude Code）的经历

- Agent 先读了 proposal 和作业要求，建议两天的计划：第一天数据、标注、基线；第二天 DistilBERT、零样本、实验、分析、仪表盘
- 代码分很多个小 commit 推送，让 git 历史体现迭代过程；每个模块都有离线单元测试（不联网、不需要 API key）
- **API key 问题**：Anthropic Console 拒绝 Columbia 邮箱和新注册，Gemini 也不行 → 没有 API key。改成在 Claude Code 里用 8 个 Claude 子代理分批标注 2,001 条训练数据（每批约 250 条），用和 API 脚本一模一样的提示词；金标准上的零样本预测也是这样做的（子代理看不到 Jennie 的标签）
- **云端环境的网络限制**：Claude Code 云端环境访问不了 play.google.com 和 Hugging Face → 爬数据和训练 DistilBERT 都在 Jennie 的 Mac 上跑
- **GitHub**：一开始 agent 推送失败，需要安装 Claude GitHub App；仓库是空的，第一个推上去的分支变成了默认分支，agent 没有权限改默认分支，需要 Jennie 在 GitHub 设置里改成 main
- **git pull 冲突**：Jennie 本地有未跟踪的数据文件，而 GitHub 上已有同名文件，pull 会报错。agent 第一次给的命令（`mv data/labels/*.csv`）会把她正在标注的 gold_labels.csv 一起挪走，后来发现并改正了
- **第一轮 DistilBERT 训练不够**：agent 一开始设的 4 个 epoch 太少，看结果后诊断（验证 F1 还在涨、小数据只更新 52 次），改成 v2 后从 0.683 提升到 0.789。这是一次“看结果 → 找原因 → 改 → 再跑”的完整迭代
- **Mac GPU 报错**：冻结编码器的实验在 Apple MPS 上崩溃（PyTorch 的 scaled_dot_product_attention 在 MPS 上不支持 dropout）。修复：在 MPS 上改用 eager attention；同时让实验脚本跳过已有结果的实验，不用重跑
- 好的方面：（Jennie 自己补充）
- 不好的方面：（Jennie 自己补充）

## 8. 相关工作（可核实的文献）

- App 评论分类：
  - Maalej & Nabil (2015). Bug report, feature request, or simply praise? On automatically classifying app reviews. IEEE RE 2015. https://doi.org/10.1109/RE.2015.7320414
  - Panichella et al. (2015). How can I improve my app? Classifying user reviews for software maintenance and evolution. ICSME 2015. https://doi.org/10.1109/ICSM.2015.7332474
  - Khalid, Shihab, Nagappan & Hassan (2015). What do mobile app users complain about? IEEE Software 32(3). https://swag.uwaterloo.ca/publications/what-do-mobile-app-users-complain-about.html
  - Guzman & Maalej (2014). How do users like this feature? A fine grained sentiment analysis of app reviews. IEEE RE 2014. https://doi.org/10.1109/RE.2014.6912257
- Transformer 模型：
  - Devlin et al. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL. https://arxiv.org/abs/1810.04805
  - Sanh et al. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. https://arxiv.org/abs/1910.01108
  - Wolf et al. (2020). Transformers: State-of-the-art natural language processing. EMNLP Demos. https://arxiv.org/abs/1910.03771
- 用 LLM 做标注：
  - Gilardi, Alizadeh & Kubli (2023). ChatGPT outperforms crowd workers for text-annotation tasks. PNAS 120(30). https://arxiv.org/abs/2303.15056
  - Wang et al. (2021). Want to reduce labeling cost? GPT-3 can help. Findings of EMNLP. https://arxiv.org/abs/2108.13487
  - Törnberg (2023). ChatGPT-4 outperforms experts and crowd workers in annotating political Twitter messages with zero-shot learning. https://arxiv.org/abs/2304.06588
- 多标签分类：
  - Tsoumakas & Katakis (2007). Multi-label classification: An overview. International Journal of Data Warehousing and Mining 3(3).

## 9. 待补充

- 仪表盘截图
