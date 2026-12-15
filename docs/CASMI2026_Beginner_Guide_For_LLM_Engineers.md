# 从 LLM 底层架构到质谱分子识别：Enveda CASMI 2026 全景新手入门指南

如果你熟悉 **Transformer、位置编码（RoPE / Sinusoidal PE）、对比学习（CLIP / InfoNCE）、RAG 粗排与精排、Reward Hacking 和预训练数据去重**，但从未接触过分析化学或串联质谱（MS/MS），这份指南就是为你写的。

下面我们将把整个 Enveda CASMI 2026 项目的所有化学概念、数据结构、自研模型与工程踩坑，逐一翻译成你最熟悉的 LLM 底层原语。读完之后，你不仅能看懂每一行核心代码，还能直接复盘我们如何在 7,425 支队伍中从公榜 `0.223` 打到 `0.423`，并最终在私榜暴涨 **+4,444 名**、以 **第 221 名（Top 2.98%，银牌，`0.387`）** 反超公榜第 1 名的完整泛化逻辑。

---

## 1. 一句话看懂赛题：这不是生成任务，而是跨模态极端长尾 RAG

在化学实验里，科学家拿到一种未知天然产物，不知道它的分子式和化学结构，于是把它放进 **串联质谱仪（Tandem Mass Spectrometry, MS/MS）**。仪器分两步工作：
1. 先给完整分子贴上一个带电标签（例如加一个质子变成 `[M+H]+`），极高精度地称出它的总重量（精度达到百万分之几 **ppm**）。
2. 再用惰性气体按一定 **碰撞能量（Collision Energy, CE）** 把它撞碎，称出所有带电碎片的质量与相对数量，输出一张“横轴是碎片质量 `m/z`、纵轴是强度 `intensity`”的柱状图，这就是 **MS/MS 谱图**。

如果你用 LLM 的视角来看，这套系统完全等价于一个 **跨模态检索排序系统（Cross-Modal Retrieve-then-Rerank）**：

| 质谱与化学概念 | LLM / RAG 底层精确类比 | 在本项目中的实际含义 |
|---|---|---|
| **分子结构（SMILES）** | 原始文档（Document） | 用 ASCII 字符串表示的二维分子图，例如阿司匹林 `CC(=O)Oc1ccccc1C(=O)O` |
| **MS/MS 谱图（Peaks）** | 用户的无序查询词袋（Query） | 一组 `(m/z, intensity)` 连续浮点峰对，无固定先后顺序 |
| **母离子质量 `precursor_mz`** | 文档的精确字节长度约束 | 误差仅 `±5–20 ppm`，瞬间把 1.059 亿 PubChem 候选砍到几千~几万 |
| **加合离子 `adduct`** | 输入模板前缀 / 编码头 | 如 `[M+H]+`（加 1 个质子 `+1.007276 Da`）或 `[M-H]-`（丢 1 个质子） |
| **碰撞能量 `CE`** | 切词粒度 / 温度参数 | 低 CE 只切出大块骨架；高 CE 把分子打成极细的底层碎片 |
| **中性丢失 `NL = precursor - peak`** | 残差块 / 被切掉的后缀质量 | 碎片质量告诉我们“留下了什么”，`NL` 告诉我们“刚刚掉下去了什么基团” |
| **互变异构规范化 + `InChIKey[:14]`** | Unicode NFKC 规范化 + 大小写折叠 | 同一分子有多种 SMILES 写法与互变异构体，判分前统一折叠为 14 位骨架哈希 |
| **评估指标 `MRR@25`** | RAG Top-25 排序倒数均值 | 正确答案排第 1 得 `1.0`，排第 2 得 `0.5`，排第 25 得 `0.04`，没进前 25 得 `0` |

### 为什么这个比赛这么难？三类考题决定上限

隐藏测试集包含三类难度迥异的分子：
- **Class 1（约 28%，Cache Hit）**：该分子的实验谱图已经存在于训练库或公开外部谱库中，但可能由不同型号仪器（如 Orbitrap vs Enveda timsTOF）或不同碰撞能量测得，存在一定噪声与峰强漂移。
- **Class 2（约 20%，Zero-Shot 跨模态检索）**：分子存在于 1.059 亿的 **PubChem** 或天然产物库（LOTUS / COCONUT）中，但人类从未测过它的 MS/MS 谱图。系统必须凭“看懂质谱碎片规律”在海量同分异构体中把它揪出来。
- **Class 3（约 52%，Out-of-KB 新结构发现）**：自然界的新天然产物，既没有谱图，甚至根本不在 PubChem 里。想要答对它，系统必须先从已知相似母体出发，用化学反应规则或虚拟衍生库（如 `VT0 47.7M`）把新分子“造”出来，再排序打分。

---

## 2. 数据防泄漏与反事实审计：对照 LLM 的评测污染与 Shortcut 检测

### 2.1 为什么普通 GroupKFold 会漏题？

官方训练集 `train.parquet` 有 **2,539,608 张谱图**、**275,810 个原始分子 ID**。做 LLM 预训练时，如果你只按精确字符串去重，改几个空格的近似重复样本还是会跨过训练/测试边界。化学里有一个一模一样的坑：**互变异构体（Tautomer）**。同一个分子的氢原子和双键位置微调后，原始 `InChIKey14` 会变，但经过官方 `RDKit 2026.03.3` 规范化后会映射到同一个哈希，甚至存在 `A -> B -> C` 的 2 跳链条（实测漂移率 **1.584%**）。

我们在 `src/cv/split.py` 中像做 **MinHash 传递闭包去重** 一样，构造无向图并提取连通分量，合并了 **1,625 对互变异构体孪生体**，得到 **274,185 个零泄漏结构分组**，再划分 5 折并锁定 `1,750` 组 Golden Val（含全部 `250` 个与测试集同仪器的 timsTOF 天然产物）。

### 2.2 什么是反事实质谱检验？——质谱界的 Reward Hacking 探针

多模态 LLM 里有个经典翻车现象：把 VQA 题目里的图片涂黑，模型照样靠语言先验蒙对一半。质谱检索里也一样：PubChem 里每个分子都有“文献出现次数”（`doc_pop`，类似语料库里的词频）。很多看似高分的模型其实根本没看懂质谱，只是在同质量窗口里无脑把最常见的明星分子排第 1。

我们把 `arXiv:2611.28096v1` 的**反事实替换测试（Counterfactual Mass-Matched Swap）**写进了本地验收标准（`src/pipeline/run_golden_eval.py`）：把质量几乎相同的两个不同分子的 MS/MS 谱图互换，看模型得分掉多少。
- 物理基线换谱后只掉 `0.0254`（说明大部分分数靠先验和粗粒度质量）。
- 接入自研双神经网络后，换谱跌幅飙升 12 倍至 **`+0.3318`**，硬性证明网络真的学会了用碎片峰分辨同分异构体。

### 2.3 零 NIST 合规边界

就像 LLM 比赛严禁混入受版权保护或泄露的测试集一样，CASMI 2026 严禁使用商业闭源谱库 **NIST** 及其一切衍生权重。我们的外部数据加载器（`src/data/external_channels.py`）内置硬编码合规守卫，每次加载 GNPS 外部库时自动强制 `EXTLIB_NIST_CLEAN = True`，实时剔除其中混入的 **117 条 NIST 记录**，并用单元测试锁死（`tests/test_external_compliance.py`）。

---

## 3. 全链路架构鸟瞰：工业级四段式 RAG 漏斗

把 `notebooks/kaggle_optionA_cleanroom.py` 的 1,628 行主推理流程抽象出来，它就是一套极其标准的工业级多路召回 + 精排 + 验证系统：

```
输入：未知分子的 K 张 MS/MS 谱图 (precursor_mz, adduct, CE, peaks)
  │
  ├─► [Stage 0: 倒排索引与精确/近似查表]  ← 类比 BM25 + kNN-LM
  │     • 100% 覆盖 0.02 Da 碎片+中性丢失倒排索引 (train.parquet 2-CE + MassBank + GNPS)
  │     • Exact Match 命中 → 解决 Class 1（已知谱库）
  │     • Analog Propagation（4-FP 多拓扑相似度传播）→ 用相似已知分子推导出未知分子结构线索
  │
  ├─► [Stage 1: 1.059 亿库质量过滤 + 稀疏指纹粗排]  ← 类比 SPLADE / Dense Retrieval
  │     • 精确质量窗口 (±10–20 ppm，校准中心 +2.0 ppm) 过滤 1.059 亿 PubChem + 71 万天然产物核心池
  │     • 9 路 Stage-1 模型（5x fold-safe FPNet + v3/feB + DreaMS 质谱基座）打分
  │     • 10 元素计数头 (C,H,N,O,P,S,F,Cl,Br,I) 过滤分子式不匹配的噪声候选
  │     • 截断至 Top-240 唯一 InChIKey14 候选
  │
  ├─► [Stage 2: 四路自研正交神经网络 + 双引擎精排]  ← 类比 Multi-Tower + Cross-Encoder
  │     • 自研 4 大架构共 24 个权重：
  │         1) MultiSpecContrastive (5折 Morgan 双塔)
  │         2) ConditionalForwardMS2 0.10 Da (5折 FiLM 正向谱图预测)
  │         3) GraphForwardMS2 v2 (5折 2D GINE 图正向谱图预测)
  │         4) GraphMultiSpec (9折 2D GINE 图多谱对比双塔，最高 95.8% Top-1)
  │     • 协同外部合规通道：Sanpier v1 + x1full + MIT v4b (160特征引擎) + APRIOR 离子化先验
  │     • 零先验纯谱融合 (PureSpec Quad / zero_ml_v16) + 子集对齐双引擎融合
  │
  └─► [Stage 3: 物理键断裂验证 + Class 3 虚拟衍生 + 全局图协同]  ← 类比 Code Verifier + Self-Consistency
        • Top-60 送入 ICEBERG 2.1 + GLACIER（物理键断裂 DAG 模拟器，支持 AS355 补偿）
        • Ranks 3–25 送入 FR3to25 碎片图重排器
        • Class 3 候选：35 条生物合成 SMARTS + VT0 47.7M 虚拟库 + SMARTS 稳定性过滤（误杀率 0.04%）
        • 测试集内部全加合离子分子网络 (WithinTestMolecularNetwork) + 全局唯一性去重 (UNIQ 1.1)
        ▼
输出：Top-25 合法且去重后的 SMILES 排序列表
```

---

## 4. 解剖四大自研神经网络：全部用你熟悉的 Transformer / PyTorch 原语拆解

### 4.1 `MultiSpecContrastiveScorer`：质谱界的 CLIP（`src/models/multispec_scorer.py`）

**核心痛点**：LLM 的输入是离散 Token ID，直接查 `nn.Embedding`；但 MS/MS 谱图是一组连续浮点质量 `m/z`（比如 `147.0441 Da`）和强度，既不能粗糙分桶（会丢失毫道尔顿精度），又没有天然语序。

**我们的设计**：
1. **连续值版 RoPE / 正弦编码（`MultiScaleFourierEncoder`）**：用对数均匀分布的频率，覆盖 `0.005 Da`（分辨不同元素组成的细微质量差）到 `2000 Da`（全局分子量尺度）的周期。每个碎片峰同时编码绝对质量 `m/z` 和中性丢失 `NL = precursor_mz - m/z`，再拼接原始强度、`log1p(100 * intensity)` 和相对质量比，映射为一个 `d_model=512` 的 Peak Token。
2. **Pre-LN 双向 Transformer（`SingleSpectrumEncoder`）**：把母离子质量、加合离子 Embedding 和碰撞能量统计拼成 `[CLS]` Token，和所有碎片 Peak Token 一起送进 `6 层 / 8 头 / Pre-LN / GELU` 的 Transformer Encoder。这里用 Bidirectional Attention（无因果掩码），因为碎片之间没有先后顺序，本质上是 **Set Transformer**。
3. **跨谱图注意力池化**：一个测试分子常常配有 `K` 张不同碰撞能量或不同加合离子的谱图。我们用一层 `float32` 软注意力把 `K` 张谱图的 `[CLS]` 向量加权汇总成一个分子级表征（强制 `float32` 是为了避免 `bf16` 下全 Padding 掩码溢出成 NaN）。
4. **同分子式难负例 InfoNCE**：另一侧的 `StructureEncoder` 用 2 层残差 MLP 编码分子的 `2048-bit Morgan 指纹 + 25 维无立体理化描述符`。如果只做普通 batch 内随机负采样，模型闭着眼睛靠分子量就能区分绝大多数负例；因此训练时专门挖掘**同分子式异构体作为难负例（Hard-Negative Isomer InfoNCE）**，逼着注意力机制去关注真正决定局部结构的细微碎片峰。

### 4.2 `ConditionalForwardMS2Verifier`：FiLM 调制的正向“反向出题”模型（`src/models/forward_ms2.py`）

双塔对比学习是“由谱猜结构（Inverse）”，但只靠逆向检索很容易学到候选库偏差。就像 LLM 推理时做 **Reverse Verification（让模型根据候选答案反向推演题目，看和原题吻合度）** 一样，我们构建了正向物理模型：输入候选分子结构 + 条件 `(adduct, CE)`，直接预测它应该打碎出的 MS/MS 谱图，再和真实测试谱图算余弦相似度！

三个核心设计非常值得 LLM 工程师借鉴：
- **FiLM 条件注入（类似 DiT 的 AdaLN）**：加合离子和碰撞能量通过 MLP 生成缩放和平移参数 `(gamma, beta)`，逐层调制残差网络：`h = norm(x) * (1 + gamma) + beta`。这让同一个分子在低 CE 和高 CE 下能输出截然不同的碎片分布。
- **双向门控输出头（Forward `m/z` + Reverse Neutral-Loss）**：小碎片（如 `m/z = 91` 苄基阳离子）位置固定，适合正向头 `fwd_head` 直接预测；但大碎片往往是“母离子丢掉一分子水 `-18 Da` 或糖基 `-162 Da`”，绝对位置随母离子变动，于是用反向头 `rev_head` 预测中性丢失，再通过 `torch.gather` 平移对齐到 `pre_bin - bin_idx`，最后由 `sigmoid` 门控融合！同时用物理掩码把超过 `precursor_mz + 2 Da` 的非法区间硬清零。
- **分辨率缩放律（`0.25 Da -> 0.10 Da`）**：把输出词表从 4,680 桶细化到 **11,700 桶（`0.10 Da` 精度）** 后，单靠这一项改动就在本地 NP250 上直接暴涨 `+0.0264` MRR（E018）。

### 4.3 `GraphForwardMS2 v2` & `GraphMultiSpec`：为什么必须用 2D 图神经网络打破指纹天花板？

前面两个模型用的分子指纹（Morgan Fingerprint）本质上是 **分子的局部子结构 n-gram 词袋**：它会把分子的局部片段哈希进 2048 维二进制向量。就像词袋模型分不清“猫追狗”和“狗追猫”，Morgan 指纹也很难精确区分两个官能团在不同环位上的远距离拓扑差异（位置异构体）。

为此我们在 `src/models/graph_forward_ms2.py` 和 `src/models/graph_multispec.py` 里，零外部依赖（不需要装 PyG，方便 Kaggle 离线推理！）纯手写了一套 **6 层 GINE-MPNN（带边特征的图同构网络）**：
- **节点 = Token**：每个原子编码为 **38 维特征**（11 种常见元素 + 度数 + 形式电荷 + 杂化轨道 `sp/sp2/sp3` + 氢原子数 + 芳香性 + 3/4/5/6 元环标记）。
- **化学键 = 稀疏注意力边**：每条无向键拆成两条有向边，编码 **10 维边特征**（单/双/三/芳香键 + 共轭性 + 环大小 + **是否属于非环非共轭可断裂单键**——质谱最容易断的地方！）。
- **消息传递 = 邻接矩阵约束下的 Self-Attention**：每层计算 `msg = GELU(h[src] + W_e * edge_h)`，用 `index_add_` 汇聚到目标原子 `dst`，经过 Residual + LayerNorm + FFN 更新。6 层传播后，每个原子已经看到了半径 6 跳以内的精确化学拓扑！
- **实测效果惊人**：
  - `GraphForwardMS2 v2`（43.17M 参数，5 折训练于 Colab G4 Blackwell）验证集平均余弦相似度飙到 **`0.5741`**，全面碾压同级 Morgan 正向模型（`0.5417`，`+0.0324`）。
  - `GraphMultiSpec`（Peak-Attention Transformer + 6 层 2D GINE 双塔）在本地 RTX 5060 上配合 1-epoch 线性预热，5 折最高冲到 **`val_loss = 0.1336`（同分子式难负例 Top-1 准确率 `95.8%`）**！

---

## 5. 超越纯深度学习的四个关键非神经网络引擎

很多只做 LLM 的工程师容易陷入“一切靠大力出奇迹训模型”的惯性，但在 CASMI 2026 里，这四个经典算法与化学工程模块同样贡献了决定性分数：

1. **`0.02 Da` CSR 稀疏倒排峰值索引（`src/data/candidate_pool.py`）**：早期按步长抽样比对谱图既慢（`139.4 ms/mol`）又漏掉 99% 谱库。改成把碎片峰与中性丢失峰同时量化到 `0.02 Da` 桶并建 CSR 倒排索引后，一次稀疏矩阵乘就能在 `8.1 ms/mol`（提速 17 倍！）内扫完 100% 训练谱图，配合 `0.55 余弦 + 0.45 谱熵` 混合相似度，本地 Class 2 MRR 单步狂飙 **`+0.0831`**，直接助推 v12 冲破 `0.400` 大关。
2. **4-FP 多拓扑结构传播（E055）**：当你查到测试谱图和库里某已知分子 B 很像，怎么衡量候选分子 A 和 B 有多像？单用 `Morgan2`（局部 2-hop 子结构）太短视；我们将其升级为 `0.45 Morgan2 + 0.20 Morgan3 + 0.25 AtomPair + 0.10 MACCS`。其中 `AtomPair` 显式编码任意两原子之间的最短图距离，正好补齐长程位置异构体短板，零训练再赚 **`+0.0269` MRR**。
3. **测试集内部分子网络（`WithinTestMolecularNetwork`，`src/pipeline/network_sync.py`）**：这相当于推理阶段的 **Batch-Level Self-Consistency**。如果测试集里的未知分子 X 和未知分子 Y 谱图高度相似，说明它们在化学结构上大概率是近亲；如果 X 已经高置信确定结构，就能沿边把结构先验传播给 Y，同时用 `UNIQ 1.1` 避免不同未知分子把同一个结构都排在 Rank-1 互相撞车。
4. **35 条生物合成 SMARTS 与稳定性过滤（`src/class3/biosynth_enum.py`）**：把 **SMARTS** 理解成 **运行在二维分子图上的正则表达式（Graph Regex）** 就秒懂了。比如 `[O;H1:1][#6:2]>>[O:1](C)[#6:2]` 就是一条规则：“找到任意连着碳原子的羟基 `-OH`，把它替换成甲氧基 `-OCH3`（质量精确增加 `+14.015650 Da`）”。正向/逆向 35 条规则专门对付 Class 3 新天然产物；而稳定性 SMARTS 过滤器则专门拦截虚拟生成中常见的热力学垃圾（半缩醛胺、烯胺、环丙烯、偕二醇），误杀真实天然产物仅 `0.04%`，却把 Top 2–25 的化学垃圾从 323 个清到仅剩 4 个。

---

## 6. 给 LLM 工程师的 6 条跨领域血泪铁律

这些坑我们在比赛里全都真金白银踩过，换成你在做 **LLM RAG 重排、多模型融合或 Reward Model 训练** 时，规律完全一模一样：

1. **铁律 1：多阶段截断后做局部 z-score 会毁掉全局尺度（v4 教训）**
   - *现场*：Stage-1 已经在 10,000 个候选里筛出了 Top-120，大家分数其实已经非常接近（标准差只有 `0.55`）。Stage-2 如果在 Top-120 里再做一次 z-score，相当于把微小差异强行放大成 `std = 1.0`，再加固定权重的先验时比例彻底失控。
   - *LLM 映射*：RAG 精排分数融合粗排分数或业务热度时，必须保留粗排全局均值/标准差作为锚点（Anchored Normalization），绝不在小窗口内盲目重标准化。

2. **铁律 2：强统计先验混入非线性元排序器，必然触发 Shortcut Hacking（v8 / v11 教训）**
   - *现场*：把带噪声的谱图分和“命中率极高”的文献热度 `doc_pop` 一起丢给 LightGBM LambdaRank，树模型立刻把 **74.9% 的分裂增益** 押注在 `doc_pop` 上，面对低热度新分子时成绩腰斩（`0.892 -> 0.370`）。
   - *LLM 映射*：训练 Reward Model 或 Reranker 时，长度、格式、来源热度等强捷径特征必须与语义感知特征解耦。先做 **纯感知维度融合（PureSpec）**，再以极低自由度校准先验。

3. **铁律 3：异构覆盖面双引擎融合，切忌只对子集标准化（v17 教训）**
   - *现场*：引擎 B 只给头部 30 个候选打分，引擎 A 给全部 150 个候选打分。若只把引擎 B 在那 30 个候选上 z-score 成均值 `0.0`，而引擎 A 在这 30 个头部候选上的均值高达 `+1.5σ`，一平均就把头部真值全拉下水，让 19 个精确匹配被局外零分候选反超（`-0.0713` OOF）。
   - *LLM 映射*：当高成本精排器（如大模型 Cross-Encoder）只覆盖 Top-K 子集时，融合前必须将子集分数的均值和方差对齐到主引擎在该子集上的分布（Subset-Aligned Blending）。

4. **铁律 4：小心验证集的“候选池选择性偏差”（v19b 教训）**
   - *现场*：本地 OOF 文件里 98.9% 的真值恰好都在 71 万核心池内，导致离线调参疯狂削减 1.059 亿 PubChem 的配额；上线后隐藏测试集里大量只在 PubChem 存在的分子全军覆没，LB 暴跌 `-0.045`。
   - *LLM 映射*：如果离线 Eval 集天然偏向某个知识源（如维基百科），拿它调混合检索配额一定会在真实长尾流量上翻车。

5. **铁律 5：生成式候选扩张必须自带“领域合法性护栏”（v19b / v20 教训，私榜直接兑现银牌）**
   - *现场*：虚拟反应生成器不受约束地往候选池塞进了大量不稳定化学垃圾，占满接近一半的 Top 2–5 位置。v20 加上 SMARTS 稳定性过滤后公榜看似略降（`0.423 -> 0.417`），但私榜揭晓后 `v20 (0.387)` 反超 `v18b (0.386)` 并直接以 **第 221 / 7,425 名（+4,444 名，银牌）** 超越公榜第 1 名（私榜 `0.386`，第 253 名）。
   - *LLM 映射*：用 LLM 做 Query Rewrite 或合成候选文档时，必须挂载廉价、高精度的规则/语法校验器在源头过滤幻觉垃圾；即便离线或公榜分数微降，真分布下的 OOD 泛化收益会远超短期过拟合。

6. **铁律 6：静默逻辑 Bug 比崩溃报错致命一百倍（v6 教训）**
   - *现场*：质量斜率少除一个 `100.0`，代码从头跑到尾零报错，输出格式 100% 合法，但 30 万条训练集精确匹配悄悄变成了 2 条。
   - *LLM 映射*：在线离线检索管线必须配“数据体检断言”（召回率、命中数、覆盖率、Top-1 分布变化日志），每次发版强制人工或自动过审。

---

## 7. 5 分钟仓库代码导航地图

如果你想沿着本指南直接阅读项目源码，推荐按以下顺序由浅入深：

1. **先看评估与防泄漏底座**：`src/cv/canonicalize.py`（官方 `InChIKey14` 互变异构规范化）与 `src/cv/split.py`（连通分量去重 5 折切分）。
2. **再看四类自研模型（最贴近 LLM 背景）**：
   - `src/models/multispec_scorer.py`（傅里叶编码 + Pre-LN Transformer + 跨谱注意力池化）
   - `src/models/forward_ms2.py`（FiLM 条件调制 + 双向 `m/z` 与中性丢失门控头）
   - `src/models/graph_forward_ms2.py`（纯 PyTorch 6 层条件 GINE-MPNN）
   - `src/models/graph_multispec.py`（Transformer + 2D GINE 双塔对比学习）
3. **再看检索、传播与融合管线**：
   - `src/data/candidate_pool.py`（`0.02 Da` CSR 倒排索引与精确/近似谱图检索）
   - `src/pipeline/inference.py`（单分子精排、4-FP 多拓扑传播与全窗口锚定融合）
   - `src/models/pure_spec_tri_ranker.py`（零先验纯谱融合器）
   - `src/class3/biosynth_enum.py`（35 条生物合成 SMARTS 反应引擎）
4. **最后看端到端总装与实验历史**：
   - `notebooks/kaggle_optionA_cleanroom.py`（Kaggle 离线端到端总装管线）
   - `state/experiments.md`（完整 62 组实验台账 E001–E062）
   - `tests/`（71 个单元测试，能直接看到每个关键 Bug 当初是怎么被锁定复现并回归防护的）
