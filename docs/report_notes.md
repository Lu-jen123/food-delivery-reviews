# 报告素材笔记（只是素材，不是报告正文）

这个文件随项目进展持续补充。报告由 Jennie 自己写；这里只记事实、数字、出处和过程中的经历。
最后更新：2026-12-18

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

| 模型 | 训练条数 | 验证集 macro-F1 | 金标准 macro-F1 |
|---|---|---|---|
| TF-IDF | 200 | 0.557 | 0.540 |
| TF-IDF | 400 | 0.622 | 0.651 |
| TF-IDF | 800 | 0.692 | 0.641 |
| TF-IDF | 1600 | 0.737 | 0.699 |
| 零样本 Claude | 0 | — | **0.846** |
| DistilBERT | … | 待补充 | 待补充 |

- TF-IDF 金标准每类 F1：delivery 0.80、fees_pricing 0.83、customer_service 0.81、app_issues 0.70、food_quality 0.58、order_accuracy 0.47（稀有类别最差）
- 零样本 Claude 金标准每类 F1：delivery 0.91、customer_service 0.89、fees_pricing 0.86、app_issues 0.84、order_accuracy 0.83、food_quality 0.75
- Claude 与 Jennie 的一致性（Cohen's kappa）：delivery 0.87、customer_service 0.84、order_accuracy 0.81、fees_pricing 0.81、app_issues 0.80、food_quality 0.73
  - 意义：训练标签用的是同一个提示词，所以这也是“LLM 训练标签质量”的估计
- 153 条里有 35 条 Claude 和 Jennie 的标签不完全一致，列表在 `results/zero_shot_claude_disagreements.csv`（Jennie 复查中）
  - 分歧多的类别：Jennie 有而 Claude 没有：app_issues 7、fees_pricing 6、delivery 6、customer_service 6；Claude 有而 Jennie 没有：food_quality 4、customer_service 4、fees_pricing 4
- 学习曲线：TF-IDF 随训练数据增加持续上升，1,600 条还没饱和 → 更多 LLM 标签可能还有用
- 成本对比思路：零样本 LLM 最准，但每条评论都要调用一次大模型；微调后的小模型可以在本地免费、快速地给 14k 条评论打标签

## 6. 全量分析（初步，基于 TF-IDF 预测，DistilBERT 跑完后要更新数字）

- 提到各类投诉的评论比例（全部评论）：
  - delivery：Grubhub 40%，Uber Eats 29%，DoorDash 25%
  - customer_service：Uber Eats 33%，Grubhub 30%，DoorDash 26%
  - fees_pricing：Uber Eats 23%，DoorDash 21%，Grubhub 14%
  - app_issues：Grubhub 19%，DoorDash 16%，Uber Eats 15%
- 只看 1–2 星评论：Grubhub 54% 提到配送；三家客服都在 41–47%
- 版本异常（z ≥ 2）：Grubhub 2026.36（46%）、2026.26（45%）、2026.25（43%）、2026.37（38%）的 app_issues 比例远高于该 App 平均的约 19%
  - 注意多重比较：检验了很多版本 × 类别，z ≥ 2 里会有一些假阳性
- 每周趋势：10/25–12/17 窗口内三家大体平稳；Grubhub 每周样本少，波动大
- 注意：TF-IDF（balanced 权重）有过度预测的倾向：65–72% 的评论至少有一个投诉，但 24% 的评论是 5 星
- 图：`results/figures/complaint_share_by_app.png`、`results/figures/weekly_trend.png`

## 7. 使用 coding agent（Claude Code）的经历

- Agent 先读了 proposal 和作业要求，建议两天的计划：第一天数据、标注、基线；第二天 DistilBERT、零样本、实验、分析、仪表盘
- 代码分很多个小 commit 推送，让 git 历史体现迭代过程；每个模块都有离线单元测试（不联网、不需要 API key）
- **API key 问题**：Anthropic Console 拒绝 Columbia 邮箱和新注册，Gemini 也不行 → 没有 API key。改成在 Claude Code 里用 8 个 Claude 子代理分批标注 2,001 条训练数据（每批约 250 条），用和 API 脚本一模一样的提示词；金标准上的零样本预测也是这样做的（子代理看不到 Jennie 的标签）
- **云端环境的网络限制**：Claude Code 云端环境访问不了 play.google.com 和 Hugging Face → 爬数据和训练 DistilBERT 都在 Jennie 的 Mac 上跑
- **GitHub**：一开始 agent 推送失败，需要安装 Claude GitHub App；仓库是空的，第一个推上去的分支变成了默认分支，agent 没有权限改默认分支，需要 Jennie 在 GitHub 设置里改成 main
- **git pull 冲突**：Jennie 本地有未跟踪的数据文件，而 GitHub 上已有同名文件，pull 会报错。agent 第一次给的命令（`mv data/labels/*.csv`）会把她正在标注的 gold_labels.csv 一起挪走，后来发现并改正了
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

- DistilBERT 全部实验结果（完整微调、冻结编码器、学习曲线）和金标准分数
- 用 DistilBERT 重新跑的全量分析数字和图
- Jennie 复查 35 条分歧后有没有改标签
- 仪表盘截图
