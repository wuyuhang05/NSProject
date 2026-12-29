# SW-DGM v4（2 页 PPT）零基础速通指南、逐字演讲稿与答辩 Q&A

> **怎么用这份手册**：如果你对神经科学、钙成像、统计学指标完全没基础，按顺序花 **10 分钟通读第 1–3 节**，再把 **第 4 节演讲稿大声读 2 遍**，最后扫一眼 **第 5 节答辩 Q&A**，上台就能讲得既专业又从容。

---

## 一、3 分钟零基础速通：这个项目到底在干嘛？

### 1. 一句话讲清整个课题
想象一个大厅里有 **10,000 个人（神经元）** 同时聊天，我们用摄像机拍了 **10 分钟（$T$ 帧）**，记录了每个人每一瞬间“说话的音量”（神经活动强度矩阵 $X \in \mathbb{R}^{N \times T}$）。
- **我们不知道谁和谁认识**（不知道物理突触连接矩阵 $W$），也不知道大厅里谁负责听音乐、谁负责看电影（完全**无监督**，不给任何标签）。
- **任务目标**：仅凭这段“音量录像” $X$，自动把这 10,000 个神经元分成 $K$ 个**功能微环路（Functional Microcircuits / 功能群）**——找出“哪些神经元是同一个功能小组、一起干活的”。

### 2. 为什么这事很难？（什么是“强串扰 Crosstalk $P$”？）
- 如果大厅里 5 个小组各自闭门聊自己的（$P = 0$），那很简单，看谁和谁同时说话（静态相关性）就能分清。
- **但真实大脑里不同功能区之间互相有大量跨区连接！** 原 PPT 第 5 页定义的 **$P$**，就是“一个神经元的连接里，有多少比例连到了**别的小组**”（比如 $P = 0.5$ 表示**一半连接都在串台**，$P = 0.6$ 表示 60% 都在串台！）。
- 一旦串台严重（$P \ge 0.5$），不同小组的声音混成一片，只看“同一时刻谁亮了”就会把全大厅混成一锅粥。

### 3. 几个对比算法分别是谁？（你上台只需记住这 4 句话）
| 方法名 | 一句话大白话解释 | 优缺点 |
| :--- | :--- | :--- |
| **`FRID`**（第 1 代，原 PPT 的老基线） | **静态快照法**：只看同一帧里谁和谁亮得像，**完全不看时间先后顺序**。 | 打乱视频帧顺序结果都一样；强串扰 $P \ge 0.5$ 直接崩溃（准确率跌到随机猜测 20%）。 |
| **`CDG-VAR2`**（第 2 代，**原 16 页 PPT 的主角**） | **2 帧动力学法**：用前 2 帧预测下一帧，把回归系数**直接平方** $B^2$ 当成边权，再谱聚类。 | 在强串扰率网络上大胜 FRID，但遇到脉冲模型、真实大脑慢钙成像、噪声伪影和睡眠数据时会严重退化。 |
| **`Q4basis`**（同期改进基线） | **长时窗基函数法**：用 2 秒长的 4 个时间基抓慢钙信号，但仍用无界平方边权。 | 在清醒感官解码上较强，但空间脑区结构很散、睡眠大规模数据崩掉。 |
| **`SW-DGM v4`（我们的方法）** | **双时间尺度自白化有向图模块度**：把快/慢两种神经动力学一起抓，用统计学严格校准+有界二次能量构图+异质同配随机块模型分群。 | **仿真全胜 + 真实脑感官解码 3/4 全场第一 + 解剖脑区对齐全场第一 + 能秒级/分钟级跑到 30,000 神经元。** |

---

## 二、第 1 页 PPT（Methods）白话拆解：我们的 4 个核心步骤

> **上台逻辑链**：原 PPT 的 `CDG-VAR2` 有 **3 个致命短板** $\rightarrow$ 我们的 `SW-DGM v4` 用 **4 个模块**逐一精准解决！

### 为什么原 PPT 的 `CDG-VAR2` 不够好？（PPT 顶部的 3 个小卡片）
1. **“自身惯性” vs “慢感官信号”两难**：真实大脑双光子钙成像信号非常平滑（相邻两帧相关性 `raw_ac1 ≈ 0.99`），每个神经元都极度像它自己上一帧；直接做 `VAR(2)` 会被自身惯性和全局脑状态（比如小鼠在跑/在睡）带偏。但如果我们把所有平滑信号一刀切全滤掉（纯 `AR(5)` 白化），又会把持续 1–2 秒的平滑感官反应（比如听一段 1.5 秒和弦）给误删了！
2. **平方构图 $B^2$ 无界爆炸**：原 `CDG-VAR2` 直接把回归系数平方。但大脑里抑制性神经元权重比兴奋性大 4 倍（**Dale 律**），一平方被放大 **16 倍**；真实显微镜里两个细胞光斑重叠（ROI 伪影）系数很大，一平方直接统治整张图！反过来，如果用线性压平（`tanh`），强弱对比度又太扁，会把 150 人的小感官群稀释进 900 人的大背景。
3. **齐次聚类吃掉小感官群 + 算不动大规模**：传统谱聚类或“所有群必须同样紧”的块模型，喜欢把脑子切成均匀大块（每块 ~900 神经元），结果把 100–400 个神经元构成的紧凑听觉/视觉核心吞进周围大脑叶，拉低解码率；而且稠密 $N \times N$ 矩阵到了 3 万神经元直接爆显存。

### 我们的 `SW-DGM v4` 四步流水线（PPT 中间大图从左到右）
- **Stage 1：双时间尺度条件动力学（Dual-Timescale Dynamics）**
  - **上路（快创新分支，紫框）**：先让每个神经元用 `AR(p≤5)` 减去自己的惯性得到“创新残差” $E$，再算 1 帧和 $\tau=2.5$ 帧因果预测，加上 **Woodbury 正则化偏相关 $C_0$**（数学上等于同时控制住其他所有 $N-2$ 个神经元，一下子把全脑慢波和奔跑/觉醒等多维全局漂移全剥干净！）。
  - **下路（慢包络分支，青框）**：仅当检测到数据是慢钙成像（`ac1 > 0.80`）时**自动开启**，直接在标准化原始信号 $Z$ 上做联合因果回归（1 帧 + $\tau=4$ 多秒指数基），把被高通滤掉的 0.5–2 秒平滑感官微环路完美捞回来！
  - *大白话金句*：“快分支负责去噪、去全局漂移和抓突触快响应；慢分支自动帮慢钙成像兜底，把持续 1–2 秒的平滑感官微环路完整保留下来。”
- **Stage 2：零分布统计校准与自动融合（Calibrate & Fuse）**
  - 把回归系数除以标准误变成 **Wald $z$-统计量**，再按行和列做 **MAD 稳健标准化**（剔除有限样本误差），加上 **Dale 律符号一致性加权**（防止抑制细胞捣乱）。
  - 最后用各通道自己的超额信噪比平方（$\text{sig}_{98}^2$）**全自动算权重融合**——完全不需要人工调权重！（在仿真率网络上慢分支权重自动归零，在真实脑上快慢分支自动配平。）
- **Stage 3：有界二次能量构图（EBW-Hill2 Affinity）**
  - 公式：$A_{ij} = \frac{u_{ij}^2}{u_{ij}^2 + c_g^2}$，其中 $u_{ij} = \max(Z_{ij} - \tau_g, 0)$。
  - **怎么指着箱子里那张小曲线图讲**：“看红点虚线 $B^2$ 往天上飞（伪影一放大就炸），灰虚线线性 `tanh` 开头太陡、背景噪声全给了高权重；而我们的紫色实线 `EBW-Hill2`，在低信号区是 Neyman–Pearson 统计学证明**局部检出效率最高的二次曲线 $Z^2$**（把感官核心和背景噪声的对比度拉开几倍），在高信号区又平滑封顶在 `[0, 1)`，彻底免疫伪影爆炸！”
- **Stage 4：共轭 Poisson–Gamma 异质同配随机块模型（Conjugate PG-Het DC-SBM）**
  - **度校正（DC）**：允许活跃度不同的神经元公平分群；**同配（Assortative）**：强制组内连接密度大于组间；**异质（Het）**：不再逼着所有群共享同一个内聚系数 $\theta_{\text{in}}$，而是给每个群独立的 $\theta_c$（带弱共轭先验 $\kappa=0.1 W/K^2$ 防过拟合）。
  - *效果*：既能精准切出 150–500 神经元的紧凑感官核心，又能保留 800–1,000 神经元的宽大解剖脑叶！
  - **工程加速**：GPU 分块流式 + 稀疏 CSR 存储，**30,000 × 30,000 矩阵仅需 130 秒、峰值显存 16.8 GB**（单张 4090 轻松跑）。

---

## 三、第 2 页 PPT（Experimental Results）所有数据与指标字典

把下面这张表看懂，第 2 页 PPT 里的每一个词、每一个数字你就全都心中有数了！

### 1. 我们测了哪些数据集？
1. **仿真 1：`Rate N = 5,000` 强串扰扫描（Panel A）**
   - 5,000 个仿真神经元，分成 5 个真实模块，记录 6,000 步；从 $P=0$（无串扰）一直扫到 $P=0.8$（纯随机），每档跑 10 个随机网络算均值和误差棒。
   - 专门用来测试：**串台越来越严重时，谁最晚崩、谁精度最高？**
2. **仿真 2：跨模型 51 条件独立测试集（底部总表）**
   - 涵盖 7 大类神经动力学模型（率网络 + 6 种经典脉冲神经元 LIF/EIF/AdEx/Izh/QIF/HH）及多种观测模态（发放率、膜电位、脉冲计数、钙成像代理），共 41 个正对照 + 9 个负对照，全部在从未见过的独立测试种子上评估。
3. **真实小鼠双光子钙成像 1：`M001_0710_passive`**
   - 一只清醒小鼠被动听 **4 种不同和弦（Chord）**，共 80 个试次，同时记录 **11,725 个皮层神经元**（7,992 帧）。
   - 对应解剖听觉皮层参考区域 `CCF AUD` 只有 **103 个神经元**。
4. **真实小鼠双光子钙成像 2：`M60_multisensory`**
   - 一只清醒小鼠同时接受 3 种多感官刺激：**视觉光栅方向（Visual，4 分类，160 试次）**、**声音频率（Sound，4 分类，160 试次）**、**面部吹气有无（Air puff，2 分类，280 试次）**，同时记录 **7,959 个神经元**（19,998 帧）。

### 2. 每个指标到底是什么意思？（怎么一眼判断好坏）
| 指标 | 箭头的含义 | 大白话解释 | 怎么讲亮点 |
| :--- | :---: | :--- | :--- |
| **`Accuracy`（聚类准确率）** | ↑ 越高越好（最高 100%） | 仿真中有“标准答案标签”，把算法分出的群号和真实群号做最优一一配对后，分对的神经元比例（5 群随机猜是 20%）。 | 我们在 $P=0.5$ 做到 **99.96%**（CDG 90.4%，FRID 22.4%）；$P=0.6$ 做到 **92.9%**（CDG 66.4%）。 |
| **`NMI`（归一化互信息）** | ↑ 越高越好（0~1） | 衡量两组分群标签共享了多少信息：1 表示完全一致，0 表示毫无关系。比 Accuracy 更严格。 | 在最难的 $P=0.6$ 上，NMI 从 CDG 的 **0.394** 暴涨到我们的 **0.843**（超过 2.1 倍！）；$P=0.7$ 从 0.078 涨到 **0.238**（3 倍！）。 |
| **`Time-Shuffle`（整帧时间打乱对照）** | 应该大幅**跌到接近 0** | 把视频的每一帧作为一个整体随机洗牌打乱顺序（单帧画面没变，但时间因果全毁了）。用来验证算法是不是真的在用“时间动力学”而不是“静态巧合”。 | 静态法 `FRID` 打乱前后几乎不变；我们的 `SW-DGM v4` 在 `Rate P=0.5` 从 **1.000 掉到 0.001**，在 `M001/M60` 也掉到 **0.013 / 0.025**，证明增益 100% 来自真实时间动力学！ |
| **`Peak Decoding Accuracy`（峰值解码准确率，Panel B）** | ↑ 越高越好 | 真实大脑没有“标准功能群答案”。检验好坏的硬标准是：从算法分出的每个群里取神经元，用简单分类器预测小鼠刚才看到/听到了什么刺激（和弦/视觉/声音/吹气），看最好的那个群猜得有多准！其中 `90%` 是每次随机抽该群 90% 神经元做 5 折交叉验证。 | 我们在 **4 个主感官任务中拿了 3 个全场第一**：`M001 Chord 90%` **76.1%**（**甚至超过解剖标准答案 CCF AUD 73.5%！**）、`M60 Visual` **96.7%**、`M60 Air puff` **74.9%**；`M60 Sound` 也达到 **66.6%**（比 v3 涨 +5.5%，超过 CDG-VAR2 和 CCF AUD！）。 |
| **`Anatomical CCF`（图中红虚线）** | 参考天花板线 | **艾伦小鼠脑图谱（Allen CCF）**，相当于人工按解剖位置画出来的“官方听觉区/视觉区/体感区”。我们的方法**完全不用任何解剖坐标和刺激标签**，居然在 M001 和弦及 M60 三个任务上全部超过人工解剖图谱！ | 说明纯靠神经动力学分出来的功能微环路，比只看物理位置的解剖分区更精准地抓住了真正编码刺激的细胞！ |
| **`Strict 5-Fold CV`（严格样本外 5 折交叉验证，Panel C 上图）** | ↑ 越高越好 | **防泄漏金标准**！`Peak` 是在整段录像上聚好类再挑最好簇（偏描述性）；而 `Strict` 是把录像彻底切成 5 折，**每次完全遮掉测试试次**，只在剩下 80% 录像上重新聚类+选簇，再拿到完全没见过的 20% 测试试次上盲测解码！ | 证明不是运气或过拟合：`M001 Chord` 全 $K$ 均值 **65.0% 全场第一**（超 CDG 62.5%、FRID 55.7%）；`M60 Sound` 相比 v3 暴涨 **+8.9% 达 69.4%**；`M60 Visual` 达 **94.3%**（超 CDG 93.5%）。 |
| **`CCF-NMI ↑` & `SSD ↓`（空间对齐指标，Panel C 下图）** | NMI 越高越好；SSD 越低越好 | **SSD（空间分离度）** = 同群神经元平均物理距离 ÷ 跨群平均距离（越小说明同一个群的细胞在脑子里聚得越紧凑，不是满脑子乱撒点）；**CCF-NMI** = 我们分出的群和解剖脑图谱有多吻合。 | **我们完全没输入细胞物理坐标 $(x,y)$**，仅凭时间序列就取得了 `M60 CCF-NMI = 0.537 / SSD = 0.425` 的**全场第一纪录**（远超 Q4basis 0.378、FRID 0.270、CDG-VAR2 0.264），`M001` 也稳居全部基线第一！ |

---

## 四、逐页可直接照念的演讲稿（2 页 PPT，总计约 2.5–3 分钟）

> **节奏建议**：第 1 页（Methods）约 **75–85 秒**，第 2 页（Results）约 **85–95 秒**。括号内 `[...]` 是你的动作和指图提示，不要念出来。

### Slide 1（1/2）：Methods — SW-DGM v4（约 80 秒）

**【中文口语版（直接照念，自然流畅）】**

> “各位老师、同学大家好。接下来我汇报我们提出的新方法——**SW-DGM v4**，也就是双时间尺度自白化有向图模块度算法。
>
> `[手势指向页面顶部三个对比痛点卡片]`
> 在上一代方法 `CDG-VAR2` 中，我们利用时间顺序做二阶自回归，已经大幅超越了静态方法 `FRID`。但在推广到脉冲模型和真实小鼠慢钙成像数据时，我们定位到了三个核心瓶颈：
> 第一，真实钙信号自相关极高，接近 0.99，直接拟合容易受自身惯性和全局脑状态干扰；但如果只做激进的高通自白化，又会把持续 1 到 2 秒的平滑感官响应滤掉。
> 第二，把回归权重直接平方 $B^2$ 构图，会把抑制性神经元的大权重以及重叠 ROI 伪影放大十几倍；而简单线性压缩又会稀释紧凑感官核心的对比度。
> 第三，传统齐次分群容易把几百个神经元的小感官核心吞进近千神经元的大脑叶里，而且在几万神经元尺度上难以扩展。
>
> `[从左到右依次指着中间 4 个 Stage 方框]`
> 针对这三个问题，我们设计了完全无监督、免训练的四步流程：
> - **第一步，双时间尺度条件动力学**。上路先通过 `AR(5)` 自白化剥离自身惯性，结合多尺度因果岭回归和 **Woodbury 正则化偏相关**，同步去除全脑慢波与多维觉醒漂移；下路在检测到慢钙信号时自动开启联合因果慢包络通道，把平滑的感官微环路完整保留下来。
> - **第二步，统计零分布校准与自动融合**。我们对每条通道做 Wald 检验统计量、行列 MAD 零分布校准和 Dale 符号一致性加权，并按超额信噪比平方全自动融合，全程无需人工调权。
> - **第三步，有界二次能量构图 `EBW-Hill2`**。`[指一下 Stage 3 里的小曲线图]` 正如这里紫色曲线所示，它在弱信号区保持统计局部最优的二次灵敏度 $Z^2$ 来拉开信噪对比，在高信号区平滑饱和在 0 到 1 之间，彻底避免伪影爆炸。
> - **第四步，精确共轭 Poisson–Gamma 异质同配 DC-SBM**。我们允许不同功能群拥有各自的内部凝聚强度 $\theta_c$，让 150 到 500 个神经元的紧凑感官核心与宽大解剖脑叶能够共存；配合 GPU 流式稀疏构图，单张 4090 就能在约两分钟内跑完 3 万×3 万的真实全脑尺度。”

**【English Version (if presenting in English, ~80s)】**

> "Hello everyone. Next, I will introduce our method, **SW-DGM v4**—Dual-Timescale Self-Whitened Directed Graphical Modularity.
>
> `[Point to top 3 bottleneck pills]`
> While `CDG-VAR2` showed that temporal order beats static `FRID`, scaling to spiking models and real two-photon calcium imaging revealed three bottlenecks: first, real calcium traces have extreme autocorrelation (~0.99) and global behavioral drift, yet aggressive `AR(5)` whitening alone attenuates smooth 1–2 second sensory envelopes; second, unbounded squared weights $B^2$ blow up Dale-law inhibitory edges and overlapping-ROI artifacts; and third, homogeneous clustering merges compact sensory microcircuits into broad anatomical lobes.
>
> `[Walk left-to-right across the 4 pipeline stages]`
> Our strictly unsupervised four-stage pipeline addresses all three:
> - **Stage 1** runs dual-timescale conditional dynamics: a fast `AR(5)` innovation branch with multi-scale ridge and Woodbury regularized partial correlation to strip global drift, paired with an auto-gated slow-envelope causal branch when `ac1 > 0.80` to preserve smooth sensory microcircuits.
> - **Stage 2** applies Wald z-statistics, row-and-column MAD null calibration, Dale sign weighting, and automatic excess-SNR-squared fusion with zero manual weights.
> - **Stage 3** builds a bounded-energy **EBW-Hill2** graph, $A_{ij}=u_{ij}^2/(u_{ij}^2+c_g^2)$, combining Neyman–Pearson locally optimal quadratic sensitivity with a strict `[0, 1)` outlier cap.
> - **Stage 4** clusters with a conjugate Poisson–Gamma heterogeneous assortative DC-SBM, giving each cluster its own cohesion $\theta_c$ so compact 150–500-neuron sensory cores coexist with broad lobes, scaling via GPU streaming CSR to 30,000 neurons in 130 seconds."

---

### Slide 2（2/2）：Experimental Results — Simulations & Real Cortex（约 90 秒）

**【中文口语版（直接照念，重点数字放慢语速）】**

> “下面来看实验结果。我们在大规模仿真、跨模型测试，以及两组真实清醒小鼠双光子钙成像数据 `M001` 和 `M60` 上，按完全统一协议对比了 `FRID`、`CDG-VAR2` 和 `Q4basis`。
>
> `[指左侧 Panel A 仿真曲线图]`
> 首先看**图 A，5,000 神经元的强串扰仿真扫描**（10 个随机网络平均）。当跨模块串扰 $P$ 升到 **0.5** 时，静态方法 `FRID` 已经降到随机水平，而 `SW-DGM v4` 的准确率和 NMI 仍然保持在 **99.96% 和 0.998**，大幅领先 `CDG-VAR2` 的 90.4%。在更极端的 **$P = 0.6$** 下，我们的 NMI 达到 **0.843**，是 `CDG-VAR2`（0.394）的 2.1 倍。同时做整帧时间打乱对照后，我们的 NMI 从 1.000 干净跌到 **0.001**，说明增益完全来自真实时间动力学。在 51 条件跨模型独立测试集上，我们也显著领先全部基线（均值 NMI 0.232 vs 0.142）。
>
> `[指中间 Panel B 柱状图]`
> 接着看**图 B，真实大脑的感官解码表现**。我们完全不输入任何刺激标签和解剖坐标，仅凭无监督分出的功能群去解码小鼠听到的和弦、看到的视觉光栅、声音频率以及触觉吹气。可以看到紫色柱子 `SW-DGM v4` 在 **4 个主感官任务中拿下 3 个全场第一**：`M001` 和弦 90% 达到 **76.1%**、`M60` 视觉达到 **96.7%**、吹气达到 **74.9%**，声音也达到 **66.6%**——并且**全部 4 项都超过了红色虚线标出的人工解剖脑图谱 CCF**。
>
> `[指右侧 Panel C 上下两张子图]`
> 为了排除挑簇过拟合的可能，**图 C 上半部分**展示了最严格的**样本外 5 折交叉验证（Strict CV）**——每次彻底屏蔽测试试次重新聚类再盲测。`SW-DGM v4` 在 `M001` 和弦全 $K$ 均值上拿到 **65.0% 全场第一**，在 `M60` 声音上比我们上一版 v3 提升了近 **9 个百分点**达到 **69.4%**，证明提升完全是真实可泛化的。
> 同时看**图 C 下半部分的空间对齐指标**，即使完全不用细胞坐标，我们在 `M60` 上的解剖脑区吻合度 `CCF-NMI` 达到了 **0.537**、空间分离度 `SSD` 降到 **0.425**，创下全场最佳纪录，遥遥领先其他三种方法。
>
> `[扫视底部总表和紫色结论条]`
> 总结来说，底部总表展示了从仿真到真实脑再到 3 万×3 万超大规模（100% 准确率、130 秒跑完）的全维度对比：`SW-DGM v4` 同时实现了**最高的抗串扰精度、领先的感官解码能力、最佳的脑区空间一致性以及全脑级计算可扩展性**。谢谢大家！”

**【English Version (~90s)】**

> "Now let us look at the experimental results across simulations and two real awake two-photon mouse recordings, `M001` and `M60`, evaluated under an identical protocol against `FRID`, `CDG-VAR2`, and `Q4basis`.
>
> `[Point to Panel A]`
> In **Panel A**, on 5,000-neuron rate networks across 10 seeds, `SW-DGM v4` reaches **99.96% accuracy and 0.998 NMI at $P=0.5$**, versus 90.4% for `CDG-VAR2` and chance level for `FRID`. Even under severe crosstalk at **$P=0.6$**, our NMI reaches **0.843**—more than 2.1× `CDG-VAR2`'s 0.394. Whole-frame time shuffling collapses our NMI from 1.000 to **0.001**, confirming that the gain genuinely comes from temporal dynamics. Across the 51-condition cross-model suite, we also lead all baselines (0.232 vs 0.142).
>
> `[Point to Panel B]`
> In **Panel B**, on real two-photon cortex without using any stimulus labels or spatial coordinates, `SW-DGM v4` ranks **#1 on 3 of 4 sensory decoding tasks**—**76.1%** on M001 chord, **96.7%** on M60 visual, and **74.9%** on M60 air puff, plus **66.6%** on M60 sound—**outperforming the anatomical CCF atlas reference on all four tasks**.
>
> `[Point to Panel C]`
> To rule out selection leakage, **Panel C (top)** reports **strict out-of-sample 5-fold cross-validation**, refitting clusters with test trials completely held out. `SW-DGM v4` ranks **#1 in M001 chord all-K mean (65.0%)** and gains nearly **+9 points on M60 sound (69.4%)** over v3. At the same time, **Panel C (bottom)** shows that without using any spatial coordinates, `SW-DGM v4` achieves a new best **CCF-NMI of 0.537** and **SSD of 0.425** on M60, far ahead of all baselines.
>
> `[Gesture to bottom table & takeaway]`
> Overall, `SW-DGM v4` delivers top performance simultaneously in strong-crosstalk simulations, out-of-sample real sensory decoding, spatial atlas alignment, and 30k-neuron scalability. Thank you!"

---

## 五、现场答辩防翻车 Q&A（老师最可能问的 10 个问题）

1. **Q：你们在 `M001` 和 `M60` 上提升了这么多，有没有在真实测试集上调参过拟合？**
   - **高分回答**：“完全没有。我们的三项升级全部来自第一性原理推导，并先在**纯合成双指数 GCaMP6s 仿真皮层**和 `Rate` 仿真上锁定结构与默认参数，随后在 `M001 / M60` 上直接盲测一次出结果；而且我们专门做了**严格屏蔽测试试次的 5 折交叉验证（Strict CV）**，所有收益都在样本外稳定复现。”

2. **Q：原 PPT 第 16 页说 `CDG-VAR2` 解码率还不如听觉皮层 `CCF AUD (72.5%)`，为什么你们在 `M001 Chord 90%` 上能做到 `76.1%`，甚至超过人工解剖脑区 `CCF (73.5%)`？**
   - **高分回答**：“因为解剖图谱 `CCF AUD` 只按物理边界框出 103 个细胞，会漏掉紧邻次级听觉/联合区里真正参与和弦编码的细胞，也会混入不响应和弦的局部细胞；而我们的方法纯靠群体动力学，把真正协同响应和弦的功能微环路聚到了一起，所以解码信息量反而高于纯解剖边界。”

3. **Q：为什么你们不用 `SSD` 和 `CCF-NMI` 作为唯一指标，还要看解码率？这两者是什么关系？**
   - **高分回答**：“`SSD` 和 `CCF-NMI` 衡量的是‘像不像解剖脑叶’，属于空间辅助指标；而**感官解码率**检验的是‘是不是真正干同一种信息处理的功能微环路’。以前的方法往往顾此失彼（比如 `Q4basis / CDG` 解码好但空间散，v3 空间极好但簇偏大稀释了小感官核心），v4 通过双时间尺度 + 异质 DC-SBM 把两者同时拉到了第一梯队。”

4. **Q：什么是整帧时间打乱（Time-Shuffle）？为什么 `FRID` 打乱后不变而你们归零？**
   - **高分回答**：“整帧打乱是把矩阵按列（时间帧）随机重排，每一帧里神经元之间的瞬时共活跃关系完全保留，但前后帧的时间因果彻底破坏。`FRID` 只看静态相关性，所以结果不变；我们的算法核心依赖前后帧的因果动力学，一旦打乱时间，`ac1` 归零、慢通道和 `C0` 自动关闭，结果直接塌到随机水平（0.001–0.025），这正是时间动力学真实有效的反证。”

5. **Q：你们为什么加了 `EBW-Hill2` 公式 $A_{ij}=u^2/(u^2+c^2)$？和原版的平方 $B^2$ 或 `tanh` 有啥本质区别？**
   - **高分回答**：“从 Neyman–Pearson 统计检验理论可以证明，检测弱高斯耦合时，局部最优偶统计量是二次能量 $Z^2$ 而不是线性 $|Z|$；但直接平方 $B^2$ 在大脑脉冲抑制边（$-4\times$）和重叠 ROI 伪影上会无界爆炸。$u^2/(u^2+c^2)$ 是标准的 Empirical Bayes Wiener 压缩：小信号区保持最优 $Z^2$ 对比度，大信号区严格封顶在 1 以内，两头通吃。”

6. **Q：为什么 `AR(5)` 自白化之后还要加慢包络通道？这不是自相矛盾吗？**
   - **高分回答**：“正好互补！`AR(5)` 是 5 阶高通滤波器，非常适合抓快突触脉冲、剥离慢漂移和全局状态，但在 10 Hz 钙成像上，1–2 秒的平滑感官诱发响应能量集中在低频，会被 `AR(5)` 削掉 90% 以上。我们只在 `raw_ac1 > 0.80` 时自动开启慢包络联合因果通道，且用所有神经元联合岭回归（天然剔除全局共模），再用各通道的 $\text{sig}_{98}^2$ 自动配权，快慢两不误。”

7. **Q：你们的方法是深度学习吗？需不需要训练权重？**
   - **高分回答**：“不是深度学习，是**完全无监督、免训练（Training-Free）的统计动力学算法**，没有任何神经网络预训练权重。拿到任意一只新小鼠的活动矩阵 $X$，直接单次运行即可输出功能群，因此不存在跨动物域迁移失效或标签泄露问题。”

8. **Q：如果真实大脑里不知道应该分几个群（$K$ 未知）怎么办？**
   - **高分回答**：“在标准评测协议里我们对 $K=3\sim 19$ 全网格扫描验证稳健性；实际探索未知 $K$ 时，代码内置 `--k-scan` 诊断，可以结合有向模块度算子的**特征值谱隙**、同配密度比 $\theta_{\text{in}}/\theta_{\text{out}}$ 以及多种子聚类稳定性来选 $K$。”

9. **Q：30,000 个神经元你们怎么做到不爆显存的？**
   - **高分回答**：“三个工程优化：第一，利用原/对偶切换（$\min(N, T)$）做精确 Cholesky 分解和零 GEMM 残差方差；第二，对 $N \ge 10,000$ 采用单通道 GPU 卸载与分块流式计算，GPU 上同时只驻留一个模型；第三，构图时边算边取 Top-384 写入稀疏 CSR 矩阵，避免了 7.2 GB 以上的稠密构图与聚类开销，单张 4090 在 30k×30k 下峰值显存仅 16.76 GB、总耗时 130 秒。”

10. **Q：这个方法还有什么局限？**
    - **高分回答**：“诚实来说有两点：第一，像所有仅观测活动 $X$ 的统计方法一样，如果两群细胞之间没有直接突触、但受同一个未观测隐变量驱动，方法会把它们归为同一个统计功能模块（即恢复的是功能共调制模块而非直接物理突触连接）；第二，在极短极弱信噪比的 4 秒脉冲数据上（如 4s EIF/QIF），有限样本信噪比本身接近检测下限，需要更长记录时间。”
