# SW-DGM v4（2 页 PPT：方法 + 仿真模型结果）零基础速通指南、逐字演讲稿与答辩 Q&A

> **怎么用这份手册**：你完全不需要任何神经科学或统计学先验知识。花 **8–10 分钟**按顺序读完第 1–3 节，把第 4 节演讲稿大声顺两遍，再看一遍第 5 节的 10 个高频提问，上台就能讲得像做了一整年仿真研究的专家一样稳！

---

## 一、3 分钟零基础速通：我们在仿真什么？为什么这么难？

### 1. 一句话讲清整个课题
想象电脑里模拟了一张包含 **5,000 到 30,000 个神经元**的大脑网络，它们被分成 $K$ 个真实的**功能模块（功能小组）**。但我们在评测时**把真实连接矩阵 $W$ 和真实分组标签全部藏起来**，只给算法看一段神经活动的时间序列录像矩阵 $X \in \mathbb{R}^{N \times T}$（$N$ 个神经元 × $T$ 个时间步）。
- **任务目标（完全无监督）**：只看录像 $X$，把这 $N$ 个神经元重新准确地分回那 $K$ 个功能模块。

### 2. 什么是“强串扰（Crosstalk $P$）”？（接原 PPT 第 5 页）
- 参数 **$P$** 表示“一个神经元收到的突触连接里，有多少比例来自**其他模块**”。
  - $P = 0$：各模块完全闭门造车，谁亮得像就是一伙的（非常简单）。
  - $P = 0.5$：**一半连接都在跨模块串台**；$P = 0.6$：**60% 的连接都在串台**；$P = 0.8$（5 个模块均分时）：组内和组外连接概率完全一样（纯随机，理论上限为 0，用来做负对照）。
- 串台越严重，不同模块的波形就越混在一起，传统静态相关性方法会直接崩盘。

### 3. 为什么要测这么多不同的仿真模型？（接原 PPT 第 10–11 页）
原 PPT 的 `CDG-VAR2` **只在一种简单的连续“率网络（Rate）”仿真上跑得好**。但真实大脑远远不止一种信号形态！所以我们把算法放进了 **4 大类、覆盖全部难点**的仿真考场：
1. **连续率网络（Rate Network，$N=5,000$，10 种子扫 $P=0.0\sim 0.8$）**：最经典的强串扰主考场，直接对比原 PPT 的 `FRID` 和 `CDG-VAR2`。
2. **跨模型 51 条件独立测试集（7 大神经模型 × 多种观测模态）**：
   - 除了率网络，还加入了 **6 种经典脉冲神经元模型（`LIF / EIF / AdEx / Izh / QIF / HH`）**——它们更接近真实大脑的电脉冲发放，而且严格遵守生物学的 **Dale 律**（80% 兴奋细胞权重 `+1×`，20% 抑制细胞权重 `−4×`）！
   - 同时测试了 3 种记录方式：**1 ms 膜电位（voltage）**、**脉冲计数（spikes）**、**慢速钙成像代理（calcium_proxy）**，再加上 **9 项无结构负对照（`NEG`）** 专门查有没有“瞎猜造假”。
3. **拟真脑皮层仿真（`GCaMP99` 分层皮层 + `Awake` 清醒 + `Sleep` 睡眠）**：
   - `GCaMP99`：模拟真实 10 Hz 双光子钙成像（自相关 `ac1 ≈ 0.99`），把 **100–350 个神经元的紧凑感官小核心**埋进 **~1,000 个神经元的宽大脑叶**里，同时混入 3 维全局行为漂移和 40 组重叠 ROI 光学伪影！
   - `Awake` / `Sleep`：模拟高维清醒全局漂移、强 1 维睡眠慢波（全脑一起大幅度上下起伏）+ 重叠 ROI 伪影。
4. **全脑尺度算力压测（`5k → 30k × 30k`）**：直接跑 30,000 神经元 × 30,000 时间步（9 亿个数据点！），检验单张 RTX 4090 能不能不爆显存、快速跑出 100% 精度。

### 4. 几个对比算法分别是谁？
| 方法名 | 大白话定位 | 核心短板 |
| :--- | :--- | :--- |
| **`FRID`**（第 1 代，静态法） | 只看同一帧的静态快照，完全不管时间先后。 | 强串扰 $P \ge 0.5$ 直接跌到随机水平；打乱时间顺序结果都不变。 |
| **`CDG-VAR2`**（第 2 代，原 PPT 主角） | 用前 2 帧预测下一帧，把系数**直接平方 $B^2$** 构图 + 谱聚类。 | ① 被自身高自相关和全局漂移带偏；② **Dale 律下平方把 `-4×` 抑制边放大 `16×`，连无噪声真实连接矩阵都会崩塌**；③ 3 万规模爆显存。 |
| **`Basis-cal`**（同期基函数改进法） | 用多时间尺度基函数 + 校准，但在强串扰和脉冲/钙模型上仍受限于无界构图与谱聚类。 | 在 51 条件里 `36/41` 输给我们。 |
| **`SW-DGM v4`（我们的方法）** | 双时间尺度自白化动力学 + 零分布统计校准 + `EBW-Hill2` 有界二次能量构图 + 共轭异质同配 DC-SBM。 | **全部 4 大类仿真全维度领先，同时满足零误报、置换严格等变、30k×30k 单卡跑通。** |

---

## 二、第 1 页 PPT（Methods）白话拆解：4 步怎么把短板全修掉

> **上台逻辑非常顺**：先指顶部 `(1)(2)(3)` 讲 `CDG-VAR2` 为什么跨模型会翻车 $\rightarrow$ 再从左到右指着 4 个 Stage 讲我们的解法！

### 顶部的 3 个核心痛点卡片
- **(1) 自身惯性 vs 慢钙信号**：率网络和钙信号的相邻帧自相关高达 `0.95–0.99`（每个细胞极像自己上一帧），且有全局慢波漂移，会严重混淆 `CDG-VAR2`；但如果只做激进的 `AR(5)` 高通自白化，又会把持续 0.5–2 秒的平滑钙感官包络误删掉。
- **(2) Dale 律平方构图 `B²` 崩塌（最抓眼球的理论发现！）**：脉冲网络里 80% 是 `+1×` 兴奋细胞、20% 是 `−4×` 抑制细胞。直接平方会把稀疏的抑制边放大 **16 倍**，结果哪怕拿**完全无噪声的真实连接矩阵 $W_{\text{true}}$** 去做平方构图，NMI 也会从 **0.91 直接崩到 0.20**！同时光学重叠 ROI 伪影一平方也会直接霸占整张图。
- **(3) 多尺度小核心被吞 + 30k 算不动**：齐次聚类喜欢切出均匀大块，把 100–350 人的小核心吞进 1,000 人的大脑叶；而且稠密 $N \times N$ 构图到了 3 万神经元光存图就要 7.2 GB 以上，直接 OOM（爆内存/显存）。

### 中间的 4 步流水线（从左到右逐个指着讲）
1. **Stage 1：双时间尺度条件动力学（Dual-Timescale Dynamics）**
   - **紫框（快创新分支）**：先逐神经元做 `AR(p≤5)` 自白化剥掉自身惯性得到创新残差 $E$，再算 1 帧和 $\tau=2.5$ 帧因果岭回归，并加入 **Woodbury 正则化偏相关 $C_0$**（数学上等于同时控制住其他所有 $N-2$ 个神经元，把 1 维睡眠慢波和多维清醒漂移全部剥净）。
   - **青框（慢包络分支，自动门控 `ac1 > 0.80`）**：只有检测到慢钙成像时自动开启，在原始 $Z$ 上做联合因果回归（1 帧 + $\tau=4$ 多秒指数基），把被高通滤掉的 0.5–2 秒平滑感官核心精准捞回。
2. **Stage 2：零分布统计校准与自动融合（Calibrate & Fuse）**
   - 除以标准误变 **Wald $z$-统计量** $\rightarrow$ 按行和列做 **MAD 零分布标准化** $\rightarrow$ 加 **Dale 符号一致性权重**（保护兴奋/抑制平衡） $\rightarrow$ 用各通道超额信噪比平方 $\text{sig}_{98}^2$ **全自动融合**（零人工调参：在率网络上慢通道自动归零，在慢钙网络上自动配平）。
3. **Stage 3：有界二次能量构图（EBW-Hill2 Affinity）**
   - 公式：$A_{ij} = \frac{u_{ij}^2}{u_{ij}^2 + c_g^2}$，$u_{ij}=\max(Z_{ij}-\tau_g, 0)$。
   - **指着小曲线图讲**：“红点线 $B^2$ 会炸上天，灰虚线 `tanh` 开头太陡把底噪放得太大；我们的紫实线在弱信号区是 Neyman–Pearson 统计学证明**局部检出效率最高的二次曲线 $Z^2$**，在大信号区又严格封顶在 `[0, 1)`，彻底防 Dale 抑制边和伪影爆炸。”
4. **Stage 4：共轭 Poisson–Gamma 异质同配 DC-SBM（Het DC-SBM）**
   - 允许每个模块拥有自己的内部凝聚系数 $\theta_c$（带弱共轭先验 $\kappa=0.1 W/K^2$），让 100–350 神经元的小核心和 ~1,000 神经元的大脑叶在同一次分群中共存；
   - 工程上用 **GPU 分块流式 + Top-384 稀疏 CSR 构图**，30,000 × 30,000 在单张 RTX 4090 上 130 秒跑完、峰值显存仅 16.8 GB。

---

## 三、第 2 页 PPT（Simulation Results）指标与图表字典

| 图中要素 / 指标 | 大白话解释 | 你上台要报的核心数字 |
| :--- | :--- | :--- |
| **`NMI`（归一化互信息，0~1，↑ 越高越好）** | 算法分出的群与仿真“真实标准答案”有多一致：`1.0` 满分，`0.0` 随机乱猜。 | 全场所有仿真里越高越强，负对照里越接近 `0` 越诚实。 |
| **`Accuracy`（聚类准确率，0~100%，↑ 越高越好）** | 最优对齐群号后分对的神经元比例（5 个模块随机猜是 `20%`）。 | `P=0.5`: **99.96%**；`30k×30k`: **100.0%**。 |
| **图 A：`Rate N=5,000` 强串扰扫描（10 种子）** | 固定 5,000 神经元、5 个模块、6,000 步，扫 $P=0.0 \to 0.8$。 | `P=0.5`：`NMI 0.998 (99.96%)` vs `CDG 0.801 (90.4%)` vs `FRID 0.003`；`P=0.6`：`0.843` vs `0.394`（**2.1 倍**）；`P=0.7`：`0.238` vs `0.078`（**3.0 倍**）。 |
| **图 A 左下角绿框：`Time-Shuffle`（整帧时间打乱）** | 把矩阵按时间列整体洗牌，保留单帧相关性但毁掉时间因果，检验是不是真靠动力学。 | `SW-DGM v4` 从 **`1.000 → 0.001`** 干净归零；静态 `FRID` 打乱前后几乎不变。 |
| **图 B：跨模型 51 条件独立测试集（7 大模型）** | 从未调参的 10 个独立测试种子，覆盖率网络 + 6 种 E/I 脉冲模型 + 钙成像代理 + 9 项负对照。 | Rate **0.865**（#1）、16s 脉冲 **0.167**（#1）、`LIF r=0.1` **0.219**（`2.0×` CDG）、41 项正对照总均值 **0.232**（胜 `CDG 39/41`、胜 `Basis 36/41`）、9 项负对照 **0.027**（零误报）。 |
| **图 C 上图：拟真脑皮层仿真（`Ca99 / Awake / Sleep / NEG`）** | 检验双时间尺度 + 异质 DC-SBM 在真实脑物理特征下的极限表现。**Core F1** 衡量能否精准抠出埋在大脑叶里的 100–350 神经元小核心（`1.0` 为 100% 精准抠出）。 | `Ca99 8k` Core F1 从 v3 `0.464` 暴涨到 **`0.995`**，`Ca99 12k` 达到 **`1.000`**（精确率 100% 且大脑叶 NMI 保持 `0.90–0.94`）；`Awake 8k (K=22)` **0.978**、`Sleep (K=20)` **0.975**、`NEG` **0.015**。 |
| **图 C 下图：超大规模压测（`5k → 30k×30k`）** | 单张 24 GB RTX 4090 上实测 GPU 耗时（紫柱）和峰值显存（青柱）。 | `5k×10k`: `3s / 0.9 GB`；`10k×10k`: `6s / 1.7 GB`；`20k×20k` 慢钙+全局漂移: `58s / 7.5 GB`；`30k×30k` Rate `P=0.5`: **`130s / 16.8 GB`**——**全部 4 档准确率均为 `100.0%`（`NMI = 1.000`）！** |

---

## 四、逐页可直接照念的演讲稿（2 页 PPT，总计约 2.5–3 分钟）

> **节奏建议**：第 1 页（Methods）约 **75–85 秒**，第 2 页（Simulation Results）约 **80–90 秒**。括号内 `[...]` 为手势与指图提示，不要念出来。

### Slide 1（1/2）：Methods — SW-DGM v4（约 80 秒）

**【中文口语版（直接照念，自然流畅）】**

> “各位老师、同学大家好。接下来我介绍我们对原方法 `CDG-VAR2` 的全面升级——**SW-DGM v4**，即双时间尺度自白化有向图模块度算法，并汇报它在各类神经仿真模型上的系统评测结果。
>
> `[指向页面顶部三个彩色痛点卡片]`
> 原来的 `CDG-VAR2` 在连续率网络上已经证明了时间顺序远胜静态方法 `FRID`，但当我们把它推广到脉冲神经元、慢钙成像和大规模全脑仿真时，发现了三个根源性瓶颈：
> 第一，神经元很强的自身自相关和全局漂移会混淆直接自回归；但如果一刀切做强高通自白化，又会滤掉慢钙成像里 0.5 到 2 秒的平滑感官响应。
> 第二，在遵循 Dale 律的兴奋-抑制脉冲网络里，20% 的抑制性突触权重是兴奋性的 4 倍；直接把回归系数平方 $B^2$ 会把抑制边放大 16 倍——哪怕使用完全无噪声的真实连接矩阵，平方构图的 NMI 也会从 0.91 直接塌到 0.20。
> 第三，传统齐次分群容易把几百神经元的小微环路吞进上千神经元的大脑叶，且稠密构图在 2 到 3 万神经元尺度下会直接爆显存。
>
> `[从左到右依次指着中间 4 个 Stage 方框]`
> 为此，我们设计了完全无监督、免训练的四步框架：
> - **第一步，双时间尺度条件动力学**。上路先做 `AR(5)` 自白化剥离自身惯性，配合多尺度因果岭回归和 **Woodbury 正则化偏相关 $C_0$**，一次性剔除睡眠慢波与多维清醒漂移；下路在检测到慢钙信号（`ac1 > 0.80`）时自动开启联合因果慢包络通道，把平滑微环路完整保留下来。
> - **第二步，零分布统计校准与自动融合**。通过 Wald $z$-统计量、行列 MAD 零分布标准化和 Dale 符号一致性加权，再按各通道超额信噪比平方全自动融合，全程零人工调权。
> - **第三步，有界二次能量构图 `EBW-Hill2`**。`[指着 Stage 3 里的小曲线图]` 看这里的紫色曲线：它在弱信号区保持 Neyman–Pearson 局部最优的二次灵敏度 $Z^2$ 来拉开信噪对比，在强信号和伪影区平滑封顶在 `[0, 1)`，彻底根治 Dale 律和离群伪影爆炸。
> - **第四步，精确共轭 Poisson–Gamma 异质同配 DC-SBM**。为每个模块赋予独立的凝聚系数 $\theta_c$，让紧凑小核心与宽大脑叶共存，并通过 GPU 流式稀疏构图轻松扩展到 3 万×3 万规模。”

**【English Version (~80s)】**

> "Hello everyone. Next, I will present our upgraded algorithm, **SW-DGM v4**—Dual-Timescale Self-Whitened Directed Graphical Modularity—and its systematic evaluation across diverse neural simulation models.
>
> `[Point to the 3 top cards]`
> While `CDG-VAR2` outperformed static `FRID` on continuous rate networks, generalizing across spiking, calcium, and large-scale simulations exposed three bottlenecks: first, strong self-autocorrelation and global drift confound raw `VAR(2)`, yet aggressive `AR(5)` whitening alone strips smooth 0.5–2 s calcium responses; second, in E/I spiking networks following Dale's law, squaring weights $B^2$ amplifies `−4×` inhibitory edges by `16×`, collapsing even the noiseless true connectivity matrix from NMI 0.91 down to 0.20; and third, homogeneous clustering merges small microcircuits into broad lobes while dense $O(N^2)$ graphs run out of memory at 30,000 neurons.
>
> `[Walk left-to-right across the 4 stages]`
> Our strictly unsupervised four-stage pipeline solves all three:
> - **Stage 1** runs dual-timescale conditional dynamics: an `AR(5)` fast-innovation branch with multi-scale ridge and Woodbury regularized partial correlation to strip global drift, plus an auto-gated slow-envelope branch (`ac1 > 0.80`) that recovers smooth sensory microcircuits.
> - **Stage 2** applies Wald z-statistics, row/column MAD null calibration, Dale sign-consistency weighting, and automatic excess-SNR-squared channel fusion with zero manual tuning.
> - **Stage 3** builds our bounded-energy **EBW-Hill2** graph, $A_{ij}=u_{ij}^2/(u_{ij}^2+c_g^2)$, combining Neyman–Pearson locally optimal quadratic sensitivity with a strict `[0, 1)` cap against inhibitory or ROI outliers.
> - **Stage 4** clusters via a conjugate Poisson–Gamma heterogeneous assortative DC-SBM with cluster-specific cohesion $\theta_c$ and GPU CSR streaming, scaling cleanly to 30,000 neurons."

---

### Slide 2（2/2）：Simulation Results — Cross-Model Benchmarks（约 85 秒）

**【中文口语版（直接照念，重点数字放慢语速）】**

> “下面汇报四组系统仿真结果，所有方法都在完全统一的协议和独立测试种子下评估。
>
> `[指左侧图 A：Rate N=5,000 P 扫描]`
> 首先看**图 A，5,000 神经元的强串扰率网络扫描**（10 个网络平均）。当跨模块串扰 $P = 0.5$ 时，静态 `FRID` 已跌到机会水平，而 `SW-DGM v4` 的准确率和 NMI 仍高达 **99.96% 和 0.998**，大幅超越 `CDG-VAR2` 的 0.801。在更极端的 **$P = 0.6$** 下，我们的 NMI 达到 **0.843**，是 `CDG-VAR2`（0.394）的 **2.1 倍**；在 $P = 0.7$ 下更是其 **3 倍**。同时看左下角绿框的**整帧时间打乱对照**：打乱时间顺序后，我们的 NMI 从 1.000 干净跌到 **0.001**，证明全部增益都来自真实时间动力学。
>
> `[指中间图 B：51 条件跨模型柱状图]`
> 第二看**图 B，涵盖 7 大神经模型的 51 条件独立测试集**（每条件 10 个全新种子）。可以看到，无论是在率网络（NMI **0.865**）、16 秒 E/I 脉冲与钙模型（**0.167**），还是 `LIF r=0.1`（**0.219**，达到 `CDG-VAR2` 的两倍），我们全部稳居第一；在 41 项正对照里总均值 **0.232**，以 **39 胜 2 负**大胜 `CDG-VAR2`、以 **36 胜 5 负**大胜 `Basis-cal`，覆盖率 100%，且在最右边的 9 项无结构负对照上严格保持 **0.027 零误报**。
>
> `[指右侧图 C 上半部分]`
> 第三看**图 C 上半部分的拟真脑皮层仿真**。在自相关高达 0.99、包含大脑叶和重叠伪影的分层钙成像仿真中，v3 的纯 `AR(5)` 会吞掉紧凑小核心（8k 下 Core F1 只有 0.464），而我们的双时间尺度 **v4 把 8k 和 12k 的小核心恢复 F1 直接拉到了 0.995 和 1.000**（100% 精准率），同时在清醒 22 脑区（0.978）、睡眠慢波（0.975）和负对照（0.015）上全部保持近满分与零误报。
>
> `[指右侧图 C 下半部分与底部总表]`
> 最后看**图 C 下半部分的全脑规模压测**。在单张 24 GB 的 RTX 4090 上，从 5 千一直扩展到 **2 万×2 万慢钙+全局漂移（58 秒、7.5 GB 显存）**和 **3 万×3 万率网络（130 秒、16.8 GB 显存）**，我们不仅彻底避免了基线方法的爆显存问题，而且**四档规模全部取得了 100.0% 准确率和 1.000 NMI**。
> 总结来看，`SW-DGM v4` 在强串扰、跨生物模型、拟真钙成像、零泄漏对照与 3 万全脑尺度上实现了全面领先。谢谢大家！”

**【English Version (~85s)】**

> "Now let us examine four systematic simulation benchmarks, all evaluated under identical protocols on held-out seeds.
>
> `[Point to Panel A]`
> In **Panel A**, on 5,000-neuron rate networks averaged over 10 seeds, `SW-DGM v4` achieves **99.96% accuracy and 0.998 NMI at $P=0.5$**, far ahead of `CDG-VAR2` (0.801) and static `FRID` (0.003). Under extreme crosstalk at **$P=0.6$**, our NMI reaches **0.843**—**2.1×** `CDG-VAR2`'s 0.394—and **3×** at $P=0.7$. Whole-frame time shuffling cleanly collapses our NMI from 1.000 to **0.001**, confirming that the gain genuinely comes from temporal dynamics.
>
> `[Point to Panel B]`
> In **Panel B**, across the **51-condition independent cross-model test suite** spanning 7 neural models (rate plus 6 E/I spiking models across voltage, spikes, and calcium proxy), `SW-DGM` ranks **#1 in every positive family**—0.865 on rate, 0.167 on 16 s spiking, 0.219 on `LIF r=0.1` (2× `CDG-VAR2`), and 0.232 overall across all 41 positive conditions—winning **39/41 vs. `CDG-VAR2`** and **36/41 vs. `Basis-cal`** with 100% coverage and **zero false positives (0.027)** on all 9 negative controls.
>
> `[Point to Panel C top]`
> In **Panel C (top)**, on realistic `ac1 ≈ 0.99` hierarchical GCaMP6s cortical simulations with embedded 100–350-neuron sensory cores, global behavioral drift, and ROI artifacts, `SW-DGM v4`'s dual-timescale design jumps small-core F1 from 0.464/0.787 (v3) to **0.995 and 1.000** with 100% precision, while maintaining **0.978** on Awake 8k, **0.975** on Sleep SlowWave, and **0.015** on uncoupled controls.
>
> `[Point to Panel C bottom & summary table]`
> Finally, **Panel C (bottom)** demonstrates scalability on a single 24 GB RTX 4090: from 5k up to **20k×20k slow calcium with global drift (58 s, 7.5 GB)** and **30k×30k rate networks (130 s, 16.8 GB)**, `SW-DGM v4` achieves **100.0% accuracy and 1.000 NMI** across all four scales where dense baselines run out of memory. Thank you!"

---

## 五、现场答辩防翻车 Q&A（10 个仿真高频问题 + 30 秒标准答法）

1. **Q：为什么 Dale 律下 `CDG-VAR2` 的平方构图 $B^2$ 会崩塌？连真实连接矩阵都会崩吗？**
   - **答法**：“是的，我们做过直接用无噪声真实连接矩阵 $W_{\text{true}}$ 的理论上限测试。脉冲网络里 80% 兴奋细胞权重 `+1×`、20% 抑制细胞权重 `−4×`，每个细胞模块内平均只有约 1.6 条抑制边却有 12.8 条兴奋边。平方把抑制边放大 `16×`，让极稀疏的抑制边主导了整张图，理论上限 NMI 直接从 `0.91` 掉到 `0.20`。我们通过 Dale 列符号一致性加权 + 有界饱和构图 `EBW-Hill2` 把大权重自然封顶在 `[0, 1)`，从根源解决了这个问题。”

2. **Q：你们在 51 条件仿真里是怎么防调参过拟合的？**
   - **答法**：“我们严格划分了互不重叠的三套随机种子：所有机理探索和门控设计只在 `DEV` 和 `VAL` 种子完成，算法和默认阈值全部冻结（留存了 SHA-256 校验回执），PPT 上展示的 51 条件结果全部来自从未碰过的 10 个独立 `TEST` 种子。”

3. **Q：既然 `EBW-Hill2` 是二次的 $u^2/(u^2+c^2)$，为什么它在弱信号 `Rate P=0.6/0.7` 上反而比线性 `tanh` 更好？**
   - **答法**：“由 Neyman–Pearson 检验定理可以严格推导：在检测零均值高斯噪声上的微弱双向耦合 $Z \sim \mathcal{N}(\pm\mu, 1)$ 时，局部最优（Pitman 效率最高）的偶统计量正是二次能量 $Z^2$ 而不是线性 $|Z|$；同时分母 $+c^2$ 让它在大 $Z$ 处平滑饱和在 1 以内，兼具弱信号最优灵敏度和强伪影鲁棒性——10 种子仿真也实证了 `P=0.6` 从 v3 的 `0.820` 进一步涨到 `0.843`，`P=0.7` 从 `0.194` 涨到 `0.238`。”

4. **Q：为什么在 51 条件里，脉冲模型的平均 NMI（0.167–0.219）看起来比率网络（0.865）低很多？**
   - **答法**：“这是生物物理信号本身的信噪比决定的。脉冲网络里单次突触传递非常微弱稀疏，在短短 4 秒记录下（如 4s EIF/QIF），单个神经元对之间的有限样本真实回归相关只有 `0.01–0.06`，所有方法都接近信息论检测下限；但只要记录延长到 16 秒或略微降低串扰（`r=0.1`），我们的方法立刻大幅拉开差距（`16s` 比 `CDG-VAR2` 高 +66%，`LIF r=0.1` 达到 `CDG-VAR2` 的 2 倍）。”

5. **Q：为什么有了 `AR(5)` 自白化还要加慢包络分支？在 `Rate` 仿真上慢分支会不会帮倒忙？**
   - **答法**：“不会，因为我们有两层全自动无监督门控：第一，只有慢指标 `raw_ac1 > 0.80` 才尝试计算慢分支；第二，所有通道按自身 98% 分位超额信噪比平方（$\text{sig}_{98}^2$）自动赋权。在 `Rate N=5,000` 和 `20k` 纯噪声负对照上，慢分支自动检测到超额信号不足并把自己关掉（权重 = 0），而在 `GCaMP99` 分层皮层仿真上它自动生效，把小核心恢复 F1 从 `0.464` 直接提升到 `0.995`。”

6. **Q：什么是整帧时间打乱（Time-Shuffle）对照？为什么要做这个实验？**
   - **答法**：“就是把活动矩阵 $X$ 的所有时间列随机打乱。每一帧内所有神经元之间的瞬时共活跃模式 100% 保留，但跨帧的时间先后因果被彻底摧毁。静态方法 `FRID` 打乱前后输出不变；而 `SW-DGM v4` 在 `Rate P=0.5` 上 NMI 从 `1.000` 骤降到 `0.001`，直接证明算法的巨大收益确实来自于捕获了真实的跨神经元时间动力学，而不是静态巧合。”

7. **Q：为什么负对照（`NEG`）的 NMI 不是绝对的 0.0000，而是 `0.015–0.027`？**
   - **答法**：“在有限样本神经元数（比如 51 条件里 $N=50\sim 200$，$K=5$）下，任意两组完全独立的随机均匀 5 分类标签之间，有限样本 NMI 的数学期望本身就在 `0.02–0.03` 左右（不是算法漏检，而是有限样本互信息的固有偏差）；到大规模 `N=20,000` 负对照时，有限样本偏差消失，我们的 NMI 直接降到了 `0.0003`。”

8. **Q：图 C 下图里 `30k × 30k` 怎么做到只要 `16.8 GB` 显存和 `130` 秒的？**
   - **答法**：“靠四项核心工程优化：① 并行 Numba `AR(p)` 自白化零 Python 循环；② 岭回归自动在原/对偶空间切换 $\min(N, T)$ 维 Cholesky 分解，并用代数恒等式零额外矩阵乘法算残差方差；③ $N \ge 10,000$ 自动单通道 GPU 卸载与分块流式累加，同一时刻显存只留一个通道模型；④ 边流式计算边取 Top-384 写入稀疏 CSR 矩阵，彻底省掉 `O(N^2)` 稠密构图与聚类内存。”

9. **Q：你们的算法对神经元排列顺序或随机种子敏感吗？需要训练权重吗？**
   - **答法**：“完全免训练（Training-Free），没有任何神经网络权重文件。并且我们做了规范排序（Canonical Ordering）与确定性探针选取，通过了严格单元测试：任意打乱 $N$ 个神经元的输入行顺序，输出聚类结果的调整兰德系数 **ARI = 1.000000**（完全置换等变），CPU 与 GPU 后端一致性也达到 **ARI = 1.000000**。”

10. **Q：这套仿真方法有什么诚实的理论边界？**
    - **答法**：“两点诚实的边界：第一，在我们的共享隐变量反例 `CTRL_hidden_drive` 中，当完全没有直接突触连接的神经元受同一未观测模块级隐变量驱动时，所有仅看活动 $X$ 的动力学方法都会输出 `NMI = 1.0`，因此方法恢复的是**统计功能共调制模块**，不能单凭观测活动等同于直接物理突触；第二，极短时间极低信噪比（如 4 秒 EIF/QIF）下信号受有限样本下限约束，延长记录即可明显恢复。”
