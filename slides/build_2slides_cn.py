"""Build the 2-slide CHINESE Tsinghua-style SW-DGM v4 PPTX deck (Method + Simulation Results)
designed to slot directly between Page 3 (Related Work) and Page 4 (Results: M60 Real Data)
of the team presentation, with complete Chinese speaker notes embedded in the PPTX notes pane,
plus exact 1:1 16:9 visual preview PNGs for visual QA.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

ROOT = Path("/data/wuyuhang/NSProject")
SLIDES_DIR = ROOT / "slides"
ASSETS = SLIDES_DIR / "assets"
ASSETS_CN = SLIDES_DIR / "assets_cn"
RES_TALK = ROOT / "results" / "talk_bench_results"

# Fonts for preview rendering (static Noto Sans CJK SC Regular + Bold)
FONT_REG = "/data/wuyuhang/frid_algo_opt/.fonts/NotoSansCJKsc-Regular.otf"
FONT_BLD = "/data/wuyuhang/frid_algo_opt/.fonts/NotoSansCJKsc-Bold.otf"
fm.fontManager.addfont(FONT_REG)
fm.fontManager.addfont(FONT_BLD)

# Exact palette matched to the team's 5-page Chinese PPT
C_PURPLE = RGBColor(0x50, 0x21, 0x74)       # #502174 Tsinghua bar
C_PURPLE_HDR = RGBColor(0x5B, 0x23, 0x7E)   # #5B237E Bottom takeaway (Pages 4 & 5!)
C_PURPLE_SEC = RGBColor(0x70, 0x30, 0xA0)   # #7030A0 Section headings (Pages 2 & 3!)
C_LAVENDER = RGBColor(0xF6, 0xF0, 0xFA)     # #F6F0FA
C_CRIMSON = RGBColor(0xD6, 0x3B, 0x4A)      # #D63B4A SW-DGM accent (Pages 4 & 5!)
C_CRIMSON_DARK = RGBColor(0xB9, 0x1C, 0x1C) # #B91C1C
C_ROSE_BG = RGBColor(0xFD, 0xF2, 0xF4)      # #FDF2F4
C_ROSE_ALT = RGBColor(0xFB, 0xE5, 0xE9)     # #FBE5E9
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)         # #0F766E
C_TEAL_BG = RGBColor(0xEC, 0xFD, 0xF5)      # #ECFDF5
C_AMBER = RGBColor(0xB4, 0x53, 0x09)        # #B45309
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)     # #FFFBEB
C_INK = RGBColor(0x14, 0x14, 0x14)          # #141414
C_SLATE = RGBColor(0x33, 0x41, 0x55)        # #334155
C_RULE = RGBColor(0x66, 0x66, 0x66)         # #666666
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_ROW_ALT = RGBColor(0xF8, 0xFA, 0xFC)

HEX_PURPLE = "#502174"
HEX_PURPLE_HDR = "#5B237E"
HEX_CRIMSON = "#D63B4A"
HEX_CRIMSON_DARK = "#B91C1C"
HEX_TEAL = "#0F766E"
HEX_INK = "#141414"

# =============================================================================
# SPEAKER NOTES (embedded directly into PPTX Slide Notes / 备注!)
# =============================================================================
NOTES_SLIDE_1 = """【第 4 页讲稿｜Method：双时间尺度有向图模块度（SW-DGM v4）｜建议时长：1.5–2 分钟】

（衔接上一页 Related Work）
承接刚才提到的研究问题：当不同功能模块之间存在较强的跨模块串扰（即 P 增大）时，像 FRID 这样依赖静态相关性与代表性 anchor 的方法会迅速失效，因为它无法区分“直接的突触驱动”和“经过多跳传递的间接共波动”。

为了从神经群体活动矩阵 X 中把真正的直接功能连接剥离出来，我们提出了无监督算法 SW-DGM v4——双时间尺度有向图模块度方法。

【指上方三张蓝色/紫色/琥珀色卡片】
在设计算法时，我们针对仿真和真实神经数据中的三个核心难点做了针对性突破：
第一，是“自身高自相关”与“慢感觉响应”的矛盾。真实双光子钙成像信号衰减慢、单帧自相关高达 0.95 到 0.99，还带有全脑漂移；如果不去自相关，回归会被神经元自身惯性淹没；但如果只用高频差分，又会把持续 0.5 到 2 秒的慢感觉反应滤掉。
第二，是脉冲网络中 Dale 律导致的“平方构图崩塌”。生物脉冲网络中约 80% 是兴奋性神经元、20% 是抑制性神经元，但抑制突触的绝对强度往往是兴奋性的 4 倍；如果按传统做法对连接系数直接取平方 B²，抑制边会被放大 16 倍，我们在诊断中发现即使给无噪声的真实权重矩阵，平方构图也会让聚类 NMI 从 0.91 掉到 0.20。
第三，是多尺度小核心与三万级规模的瓶颈。精细感觉微回路往往只有 100 到 350 个神经元，常规均匀聚类容易把它们吞并到上千神经元的大脑区里；同时，真实数据有 1 到 3 万个神经元，直接存稠密 N×N 矩阵在单卡上会显存溢出。

【指中间 4 步流程图，从左到右】
针对这三个难点，SW-DGM v4 分为四个全自动、纯无监督的步骤：
第一步，双时间尺度条件动力学。默认开启“快分支”，先用逐神经元 AR(5) 白化去掉自身惯性，再通过岭回归提取滞后有向因果矩阵 B1、B2，并用同帧残差偏相关 C0 剥离间接串扰和全局漂移；同时，当检测到数据自相关 ac1 大于 0.80（即典型慢钙信号）时，自动激活“慢分支”，在滑窗去漂移包络 Z 上提取慢因果和慢偏相关，而在快率网络或脉冲网络中该分支自动关闭。
第二步，统计零分布校准与超额 SNR² 自动融合。对每个通道按行做 MAD 标准化转化为 Z-score，再按各通道超出零分布阈值的信噪比平方自动分配权重——全程零手工调参，遇到没有真实连接的负对照数据时还会自动将权重置零。
第三步，EBW-Hill2 有界二次能量构图。大家可以看中间这条红线：我们用 φ(z) = z² / [1 + (z/τ)²] 替代发散的平方 B²。它在弱连接区保留了最优的二次灵敏度，在强连接区平稳封顶到 τ²，彻底消除了 Dale 律的 16 倍抑制偏置和局部伪影劫持。
第四步，共轭 PG-Het 异质块聚类与 GPU 稀疏流式计算。结合稀疏对称图与共输入双视图，在度校正与异质簇先验下精准保留 100 到 350 神经元的小微回路，并通过 GPU 分块稀疏流式计算将显存压缩到单卡 4090 即可轻松运行 3 万神经元。

总而言之，SW-DGM v4 仅以活动矩阵 X 为输入，无需训练、无需空间坐标，满足严格的神经元置换不变性与确定性复现。下面我们看它在各类仿真基准上的验证结果。"""

NOTES_SLIDE_2 = """【第 5 页讲稿｜Results：跨模型仿真验证与大规模可扩展性｜建议时长：1.5–2 分钟】

为了在进入真实大脑数据之前严格检验算法的可靠性与无偏性，我们在四类由简到难的仿真基准上，与静态基线 FRID、时序基线 CDG-VAR2 以及多尺度基线 Basis-cal 进行了同协议对照。

【指左上图 A】
首先看图 A，标准 5,000 神经元强串扰率网络扫描（每点 10 个随机种子）。随着跨模块串扰概率 P 增大，静态方法 FRID（蓝色虚线）在 P=0.2 后迅速崩塌，到 P=0.4 已接近 0；时序基线 CDG-VAR2（橙色虚线）在 P=0.5 之后开始明显下滑；而我们的 SW-DGM v4（红色实线）在 P=0.5 时仍保持 99.96% 的准确率和 0.998 的 NMI，在极强串扰 P=0.6 时 NMI 达到 0.843，是 CDG-VAR2 的 2.1 倍，P=0.7 时达到 3.0 倍。
同时，看左下角绿色框里的“整帧时间打乱对照”：把时间帧顺序整体打乱后，神经元之间的静态相关性完全不变，所以 FRID 结果不变，而 SW-DGM v4 的 NMI 从 1.000 直接降到 0.001，证明我们的高准确率完全来自真实的跨时间因果动力学，而不是静态伪相关。

【指中上图 B】
第二，看图 B，我们在完全独立测试集上评估了涵盖 7 类神经动力学模型（包括率网络和 6 类遵循 Dale 律的兴奋/抑制脉冲网络，如 LIF、AdEx 等）的 51 个仿真条件。在全部 41 个正对照条件中，SW-DGM 相比 CDG-VAR2 胜出 39 个、相比 Basis-cal 胜出 36 个，有效覆盖率 100%；尤其在困难的脉冲网络如 LIF r=0.1 上达到 CDG-VAR2 的 2.0 倍，验证了 EBW-Hill2 对 Dale 律的修复效果。更重要的是最右侧 9 个无耦合负对照条件，我们的 NMI 仅为 0.027，做到了零误报、不凭空造簇。

【指右上图 C 及下方总表】
第三，看图 C，我们专门构建了更贴近真实双光子成像的“高自相关分层皮层仿真”（Ca99，单帧自相关 0.99，在约 1,000 神经元的大脑区中嵌入 100 到 350 神经元的精细感觉小核心，并叠加全局 3D 漂移和局部伪影）。可以看到，相比只有快分支的 v3，引入双时间尺度慢分支与异质块聚类的 SW-DGM v4 将 8k 和 12k 规模的小核心识别 F1 从 0.464 和 0.787 跃升至 0.995 和 1.000，同时在清醒 8k、睡眠慢波仿真上保持 0.975 以上，无耦合负对照仅 0.015。
图 C 下半部分展示了单张 RTX 4090 的大规模压测：无论是 2 万神经元叠加钙衰减与全局漂移（58.4 秒、7.5 GB 显存），还是 3 万×3 万的超大率网络（130.1 秒、16.8 GB 显存），SW-DGM v4 均达到 100.0% 的模块恢复准确率，而传统稠密构图在 3 万规模已显存溢出。

（过渡到下一页真实小鼠多感觉刺激数据）
在仿真中充分验证了强串扰、跨模型、拟真钙成像和 3 万规模可扩展性之后，接下来我们来看 SW-DGM v4 在真实小鼠全皮层双光子钙成像与多感觉刺激任务上的表现。"""


def set_run_font(run, font_name: str, size_pt: float, bold: bool = False, color: RGBColor = C_INK):
    """Set both Latin and East-Asian font faces cleanly so PowerPoint & WPS render Microsoft YaHei."""
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", font_name)


def add_team_header(slide, eng_prefix: str, cn_title: str):
    """Match exact header of Pages 4 & 5 of the team PPT:
    Times New Roman Bold English prefix + Microsoft YaHei Bold Chinese title + Tsinghua bar + logo.
    """
    tb = slide.shapes.add_textbox(Inches(0.49), Inches(0.06), Inches(10.30), Inches(0.58))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]

    r_en = p.add_run()
    r_en.text = eng_prefix
    set_run_font(r_en, "Times New Roman", 30.0, bold=True, color=C_INK)

    r_cn = p.add_run()
    r_cn.text = cn_title
    set_run_font(r_cn, "Microsoft YaHei", 27.5, bold=True, color=C_INK)

    # Top-right Tsinghua University logo (exact match)
    logo_p = ASSETS / "tsinghua_logo_clean.png"
    slide.shapes.add_picture(str(logo_p), Inches(10.90), Inches(0.04), width=Inches(2.05))

    # Thin horizontal rule across slide
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.68), Inches(12.43), Inches(0.014))
    rule.fill.solid(); rule.fill.fore_color.rgb = C_RULE
    rule.line.fill.background()

    # Thick Tsinghua purple accent bar on left
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.648), Inches(3.40), Inches(0.068))
    bar.fill.solid(); bar.fill.fore_color.rgb = C_PURPLE
    bar.line.fill.background()


def add_team_bottom_takeaway(slide, text: str, font_pt: float = 19.5):
    """Match exact bottom bold purple conclusion style of Pages 4 & 5 (no heavy box!)."""
    tb = slide.shapes.add_textbox(Inches(0.30), Inches(6.88), Inches(12.73), Inches(0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    set_run_font(r, "Microsoft YaHei", font_pt, bold=True, color=C_PURPLE_HDR)


def load_pscan_summary() -> dict[str, float]:
    df = pd.read_csv(RES_TALK / "rate_n5000_10seed_pscan.csv")
    summary: dict[str, float] = {}
    for mkey in ("FRID", "CDG_VAR2", "SW_DGM_v4"):
        sub = df[df["method"] == mkey]
        for pv in (0.5, 0.6, 0.7):
            s_p = sub[np.isclose(sub["p"], pv)]
            summary[f"{mkey}_p{pv}_nmi"] = float(s_p["nmi"].mean())
            summary[f"{mkey}_p{pv}_acc"] = float(s_p["accuracy"].mean()) * 100.0
    return summary


def build_pptx_cn(summary: dict[str, float]) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.330)
    prs.slide_height = Inches(7.500)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1 (Slots as Page 4): Method
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_team_header(s1, "Method", "：双时间尺度有向图模块度（SW-DGM v4）")

    # Lead-in subtitle bridging directly from Page 3 Related Work
    sub = s1.shapes.add_textbox(Inches(0.45), Inches(0.80), Inches(12.43), Inches(0.32))
    stf = sub.text_frame; stf.word_wrap = True
    stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    r_arr = sp.add_run(); r_arr.text = "▶ 核心思路："
    set_run_font(r_arr, "Microsoft YaHei", 13.5, bold=True, color=C_PURPLE_SEC)
    r_txt = sp.add_run()
    r_txt.text = "静态相关性（如 FRID）易混淆间接串扰与全局共漂；针对时序动力学构图的三大核心瓶颈，提出纯无监督 SW-DGM v4 框架："
    set_run_font(r_txt, "Microsoft YaHei", 12.8, bold=False, color=C_SLATE)

    # Top 3 bottleneck cards (y = 1.17 .. 2.27)
    cards = [
        ("瓶颈 1：自身高自相关 vs. 慢感觉响应",
         "钙成像单帧自相关高达 0.95–0.99 且含全脑漂移，直接回归易被自身惯性淹没；但纯高频差分又会滤掉 0.5–2 s 的慢感觉编码信号。",
         C_LAVENDER, C_PURPLE),
        ("瓶颈 2：Dale 律导致的 B² 构图崩塌",
         "生物脉冲网络含 80% 兴奋 (+1×) 与 20% 抑制 (−4×) 神经元；直接平方 B² 会将抑制边放大 16 倍，连无噪声真实权重 NMI 都从 0.91 掉至 0.20。",
         C_AMBER_BG, C_AMBER),
        ("瓶颈 3：多尺度小核心被吞 & 3 万尺度显存",
         "均匀聚类易把 100–350 神经元精细小核心吞并进 ~1,000 神经元粗脑区；稠密 O(N²) 构图在 N = 2–3 万时单卡显存溢出（OOM）。",
         C_TEAL_BG, C_TEAL),
    ]
    cw = 3.98; gap = 0.245
    for idx, (ctitle, cbody, bg_c, bd_c) in enumerate(cards):
        cx = 0.45 + idx * (cw + gap)
        sh = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx), Inches(1.17), Inches(cw), Inches(1.10))
        sh.adjustments[0] = 0.10
        sh.fill.solid(); sh.fill.fore_color.rgb = bg_c
        sh.line.color.rgb = bd_c; sh.line.width = Pt(1.15)
        tf = sh.text_frame; tf.word_wrap = True
        tf.margin_left = Inches(0.11); tf.margin_right = Inches(0.11)
        tf.margin_top = Inches(0.06); tf.margin_bottom = Inches(0.05)
        p0 = tf.paragraphs[0]
        r0 = p0.add_run(); r0.text = ctitle
        set_run_font(r0, "Microsoft YaHei", 11.8, bold=True, color=bd_c)
        p1 = tf.add_paragraph(); p1.space_before = Pt(3)
        r1 = p1.add_run(); r1.text = cbody
        set_run_font(r1, "Microsoft YaHei", 9.8, bold=False, color=C_INK)

    # Center Chinese 4-stage pipeline diagram (y = 2.38 .. 6.23)
    s1.shapes.add_picture(str(ASSETS_CN / "fig_cn_slide1_pipeline.png"), Inches(0.45), Inches(2.38), width=Inches(12.43))

    # Compact Property Strip (y = 6.32 .. 6.72)
    props = s1.shapes.add_textbox(Inches(0.45), Inches(6.32), Inches(12.43), Inches(0.42))
    ptf = props.text_frame; ptf.word_wrap = True
    ptf.margin_left = ptf.margin_right = ptf.margin_top = ptf.margin_bottom = 0
    pp = ptf.paragraphs[0]; pp.alignment = PP_ALIGN.CENTER
    for label, val in [
        ("零手工调参：", "慢分支按 ac1 > 0.80 自动启停，多通道按超额 SNR² 自适应配权   |   "),
        ("严格不变性：", "神经元置换等变、确定性复现 (ARI = 1.000)   |   "),
        ("纯无监督：", "仅输入 X，无需空间坐标"),
    ]:
        rl = pp.add_run(); rl.text = label
        set_run_font(rl, "Microsoft YaHei", 10.6, bold=True, color=C_PURPLE_HDR)
        rv = pp.add_run(); rv.text = val
        set_run_font(rv, "Microsoft YaHei", 10.6, bold=False, color=C_SLATE)

    add_team_bottom_takeaway(
        s1,
        "SW-DGM v4 融合双时间尺度条件动力学、有界二次构图与异质块聚类，在强串扰下实现稳健微回路识别",
        font_pt=18.8
    )

    # Embed Speaker Notes in Slide 1!
    ns1 = s1.notes_slide
    ns1.notes_text_frame.text = NOTES_SLIDE_1

    # =========================================================================
    # SLIDE 2 (Slots as Page 5): Simulation Results
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_team_header(s2, "Results", "：跨模型仿真验证与大规模可扩展性")

    h_pan = 3.12
    w_a = h_pan * (4.15 / 3.28)
    w_b = h_pan * (4.45 / 3.28)
    w_c = h_pan * (4.35 / 3.28)
    # Fit nicely across 12.43 inches
    scale = 12.11 / (w_a + w_b + w_c)
    h_pan *= scale
    w_a *= scale; w_b *= scale; w_c *= scale
    gap2 = (12.43 - (w_a + w_b + w_c)) / 2.0
    x_a = 0.45
    x_b = x_a + w_a + gap2
    x_c = x_b + w_b + gap2

    s2.shapes.add_picture(str(ASSETS_CN / "fig_cn_slide2_A_rate.png"), Inches(x_a), Inches(0.82), height=Inches(h_pan))
    s2.shapes.add_picture(str(ASSETS_CN / "fig_cn_slide2_B_crossmodel.png"), Inches(x_b), Inches(0.82), height=Inches(h_pan))
    s2.shapes.add_picture(str(ASSETS_CN / "fig_cn_slide2_C_cortex_scale.png"), Inches(x_c), Inches(0.82), height=Inches(h_pan))

    # Chinese Quantitative Summary Table (y = 4.02 .. 6.68)
    rows_data = [
        ["仿真基准实验（同协议对比）", "FRID", "CDG-VAR2", "Basis / v3", "SW-DGM v4 (本文)", "核心结论"],
        ["强串扰率网络 N=5k (10种子): P=0.5 / 0.6 / 0.7", "0.003 / .002 / .001", "0.801 / .394 / .078", "0.995 / .820 / .194 (v3)",
         f"{summary['SW_DGM_v4_p0.5_nmi']:.3f} / {summary['SW_DGM_v4_p0.6_nmi']:.3f} / {summary['SW_DGM_v4_p0.7_nmi']:.3f}", "P=0.6–0.7 达 CDG 的 2.1×–3.0×"],
        ["跨模型 51 条件独立测试 (41正 / 9负 NMI)", "0.088 / 0.028", "0.142 / 0.029", "0.167 / 0.029 (Basis)", "0.232 / 0.027", "胜 CDG 39/41；100% 覆盖零误报"],
        ["E/I 脉冲网络：16s (6条件) / LIF r=0.1 (3条件)", "0.068 / 0.054", "0.100 / 0.111", "0.100 / 0.126 (Basis)", "0.167 / 0.219", "修复 Dale 律 (−4×)² 构图崩塌"],
        ["Ca99 高自相关分层皮层 (8k / 12k 核心 F1)", "—", "—", "0.464 / 0.787 (v3)", "0.995 / 1.000", "精准率 1.00；脑区 NMI 0.90–0.94"],
        ["清醒 8k (K=22) / 睡眠 (K=20) / 时间打乱", "— / — / 不变", "— / — / 0.001", "0.978 / 0.975 / .001", "0.978 / 0.975 / 0.001", "抗全局漂移；无静态伪相关泄漏"],
        ["单卡 4090 压测：20k 钙+漂移 / 30k 率网络", "显存溢出", "30k 溢出", "99.97% / 99.99% (v3)", "100.0% / 100.0%", "58s / 130s；峰值显存 ≤16.8 GB"],
    ]

    n_rows, n_cols = len(rows_data), len(rows_data[0])
    y_tbl = 4.02
    rh = 0.38
    tbl_shape = s2.shapes.add_table(n_rows, n_cols, Inches(0.45), Inches(y_tbl), Inches(12.43), Inches(rh * n_rows))
    tbl = tbl_shape.table
    col_widths = [3.50, 1.38, 1.46, 1.72, 1.77, 2.60]
    for ci, cw_i in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw_i)

    for ri, row in enumerate(rows_data):
        tbl.rows[ri].height = Inches(rh)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06); cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_PURPLE
            elif ci == 4:
                cell.fill.fore_color.rgb = C_ROSE_BG if ri % 2 == 1 else C_ROSE_ALT
            else:
                cell.fill.fore_color.rgb = C_WHITE if ri % 2 == 1 else C_ROW_ALT

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci in (0, 5) else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            if ri == 0:
                set_run_font(r, "Microsoft YaHei", 10.2, bold=True, color=C_WHITE)
            elif ci == 4:
                set_run_font(r, "Microsoft YaHei", 9.8, bold=True, color=C_CRIMSON_DARK)
            elif ci == 0:
                set_run_font(r, "Microsoft YaHei", 9.6, bold=True, color=C_INK)
            elif ci == 5:
                set_run_font(r, "Microsoft YaHei", 9.5, bold=True, color=C_TEAL)
            else:
                set_run_font(r, "Microsoft YaHei", 9.5, bold=False, color=C_SLATE)

    add_team_bottom_takeaway(
        s2,
        "SW-DGM v4 在强串扰、多模型脉冲、拟真钙成像及 3 万尺度仿真中全面领先，奠定真实脑数据验证基础",
        font_pt=18.8
    )

    # Embed Speaker Notes in Slide 2!
    ns2 = s2.notes_slide
    ns2.notes_text_frame.text = NOTES_SLIDE_2

    out_pptx = SLIDES_DIR / "SW_DGM_v4_2Slides_CN.pptx"
    prs.save(str(out_pptx))
    print("Saved editable Chinese PPTX:", out_pptx)

    # Read-back verification of embedded notes
    prs_chk = Presentation(str(out_pptx))
    for i, sl in enumerate(prs_chk.slides, 1):
        nt = sl.notes_slide.notes_text_frame.text
        print(f"  Verified Slide {i} embedded speaker notes: {len(nt)} chars | starts with: {nt[:38]!r}")
    return out_pptx


def fp(bold: bool = False, size: float = 9.0) -> fm.FontProperties:
    return fm.FontProperties(fname=FONT_BLD if bold else FONT_REG, size=size)


def render_cn_previews(summary: dict[str, float]):
    """Render exact 1:1 16:9 visual composite previews (1999x1125) matching PPTX coordinates for visual QA."""
    logo = np.asarray(Image.open(ASSETS / "tsinghua_logo_clean.png"))

    def init_canvas(eng_prefix: str, cn_title: str):
        fig = plt.figure(figsize=(13.330, 7.500), dpi=150)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 13.330); ax.set_ylim(7.500, 0)
        ax.axis("off")
        ax.text(0.49, 0.36, eng_prefix + cn_title, fontproperties=fp(True, 22.0), color=HEX_INK, va="center", ha="left")
        ax.imshow(logo, extent=[10.90, 10.90 + 2.05, 0.04 + 2.05 * (logo.shape[0] / logo.shape[1]), 0.04], zorder=5)
        ax.add_patch(Rectangle((0.45, 0.68), 12.43, 0.014, facecolor="#666666", edgecolor="none"))
        ax.add_patch(Rectangle((0.45, 0.648), 3.40, 0.068, facecolor=HEX_PURPLE, edgecolor="none"))
        return fig, ax

    def draw_bottom_takeaway(ax, txt: str):
        ax.text(6.665, 7.12, txt, fontproperties=fp(True, 14.5), color=HEX_PURPLE_HDR, va="center", ha="center")

    # Preview Slide 1
    fig1, ax1 = init_canvas("Method", "：双时间尺度有向图模块度（SW-DGM v4）")
    ax1.text(0.45, 0.96, "▶ 核心思路：", fontproperties=fp(True, 10.6), color="#7030A0", va="center", ha="left")
    ax1.text(1.62, 0.96, "静态相关性（如 FRID）易混淆间接串扰与全局共漂；针对时序动力学构图的三大核心瓶颈，提出纯无监督 SW-DGM v4 框架：",
             fontproperties=fp(False, 10.1), color="#334155", va="center", ha="left")
    cards = [
        ("瓶颈 1：自身高自相关 vs. 慢感觉响应",
         "钙成像单帧自相关高达 0.95–0.99 且含全脑漂移，直接回归\n易被自身惯性淹没；但纯高频差分又会滤掉 0.5–2 s 的慢感觉\n编码信号。",
         "#F6F0FA", "#502174"),
        ("瓶颈 2：Dale 律导致的 B² 构图崩塌",
         "生物脉冲网络含 80% 兴奋 (+1×) 与 20% 抑制 (−4×) 神经元；\n直接平方 B² 会将抑制边放大 16 倍，连无噪声真实权重 NMI\n都从 0.91 掉至 0.20。",
         "#FFFBEB", "#B45309"),
        ("瓶颈 3：多尺度小核心被吞 & 3 万尺度显存",
         "均匀聚类易把 100–350 神经元精细小核心吞并进 ~1,000\n神经元粗脑区；稠密 O(N²) 构图在 N = 2–3 万时单卡显存\n溢出（OOM）。",
         "#ECFDF5", "#0F766E"),
    ]
    cw = 3.98; gap = 0.245
    for idx, (ct, cb, fc, ec) in enumerate(cards):
        cx = 0.45 + idx * (cw + gap)
        ax1.add_patch(FancyBboxPatch((cx, 1.17), cw, 1.10, boxstyle="round,pad=0.0,rounding_size=0.10",
                                     facecolor=fc, edgecolor=ec, lw=1.2))
        ax1.text(cx + 0.12, 1.37, ct, fontproperties=fp(True, 9.5), color=ec, va="center")
        ax1.text(cx + 0.12, 1.86, cb, fontproperties=fp(False, 7.9), color=HEX_INK, va="center", linespacing=1.34)

    p1_img = np.asarray(Image.open(ASSETS_CN / "fig_cn_slide1_pipeline.png"))
    p1_h = 12.43 * (p1_img.shape[0] / p1_img.shape[1])
    ax1.imshow(p1_img, extent=[0.45, 0.45 + 12.43, 2.38 + p1_h, 2.38], zorder=4)

    ax1.text(6.665, 6.53,
             "零手工调参：慢分支按 ac1 > 0.80 自动启停，多通道按超额 SNR² 自适应配权   |   "
             "严格不变性：置换等变、确定性复现 (ARI = 1.000)   |   纯无监督：仅输入 X",
             fontproperties=fp(True, 8.6), color="#334155", va="center", ha="center")
    draw_bottom_takeaway(ax1, "SW-DGM v4 融合双时间尺度条件动力学、有界二次构图与异质块聚类，在强串扰下实现稳健微回路识别")
    out1 = SLIDES_DIR / "preview_cn_slide1_method.png"
    fig1.savefig(out1, dpi=150)
    plt.close(fig1)

    # Preview Slide 2
    fig2, ax2 = init_canvas("Results", "：跨模型仿真验证与大规模可扩展性")
    h_pan = 3.12
    w_a = h_pan * (4.15 / 3.28); w_b = h_pan * (4.45 / 3.28); w_c = h_pan * (4.35 / 3.28)
    scale = 12.11 / (w_a + w_b + w_c)
    h_pan *= scale; w_a *= scale; w_b *= scale; w_c *= scale
    gap2 = (12.43 - (w_a + w_b + w_c)) / 2.0
    x_a = 0.45; x_b = x_a + w_a + gap2; x_c = x_b + w_b + gap2
    for fn, xx, ww in [("fig_cn_slide2_A_rate.png", x_a, w_a),
                       ("fig_cn_slide2_B_crossmodel.png", x_b, w_b),
                       ("fig_cn_slide2_C_cortex_scale.png", x_c, w_c)]:
        im = np.asarray(Image.open(ASSETS_CN / fn))
        ax2.imshow(im, extent=[xx, xx + ww, 0.82 + h_pan, 0.82], zorder=4)

    rows_data = [
        ["仿真基准实验（同协议对比）", "FRID", "CDG-VAR2", "Basis / v3", "SW-DGM v4 (本文)", "核心结论"],
        ["强串扰率网络 N=5k (10种子): P=0.5 / 0.6 / 0.7", "0.003 / .002 / .001", "0.801 / .394 / .078", "0.995 / .820 / .194 (v3)",
         f"{summary['SW_DGM_v4_p0.5_nmi']:.3f} / {summary['SW_DGM_v4_p0.6_nmi']:.3f} / {summary['SW_DGM_v4_p0.7_nmi']:.3f}", "P=0.6–0.7 达 CDG 的 2.1×–3.0×"],
        ["跨模型 51 条件独立测试 (41正 / 9负 NMI)", "0.088 / 0.028", "0.142 / 0.029", "0.167 / 0.029 (Basis)", "0.232 / 0.027", "胜 CDG 39/41；100% 覆盖零误报"],
        ["E/I 脉冲网络：16s (6条件) / LIF r=0.1 (3条件)", "0.068 / 0.054", "0.100 / 0.111", "0.100 / 0.126 (Basis)", "0.167 / 0.219", "修复 Dale 律 (−4×)² 构图崩塌"],
        ["Ca99 高自相关分层皮层 (8k / 12k 核心 F1)", "—", "—", "0.464 / 0.787 (v3)", "0.995 / 1.000", "精准率 1.00；脑区 NMI 0.90–0.94"],
        ["清醒 8k (K=22) / 睡眠 (K=20) / 时间打乱", "— / — / 不变", "— / — / 0.001", "0.978 / 0.975 / .001", "0.978 / 0.975 / 0.001", "抗全局漂移；无静态伪相关泄漏"],
        ["单卡 4090 压测：20k 钙+漂移 / 30k 率网络", "显存溢出", "30k 溢出", "99.97% / 99.99% (v3)", "100.0% / 100.0%", "58s / 130s；峰值显存 ≤16.8 GB"],
    ]
    col_widths = [3.50, 1.38, 1.46, 1.72, 1.77, 2.60]
    y0 = 4.02; rh = 0.38
    for ri, row in enumerate(rows_data):
        xc = 0.45
        for ci, (val, cw_i) in enumerate(zip(row, col_widths)):
            fc = HEX_PURPLE if ri == 0 else (("#FDF2F4" if ri % 2 == 1 else "#FBE5E9") if ci == 4 else ("white" if ri % 2 == 1 else "#F8FAFC"))
            ax2.add_patch(Rectangle((xc, y0 + ri * rh), cw_i, rh, facecolor=fc, edgecolor="#CBD5E1", lw=0.6))
            tc = "white" if ri == 0 else (HEX_CRIMSON_DARK if ci == 4 else (HEX_INK if ci == 0 else (HEX_TEAL if ci == 5 else "#334155")))
            bld = (ri == 0 or ci in (0, 4, 5))
            ha = "left" if ci in (0, 5) else "center"
            tx = xc + 0.07 if ha == "left" else xc + cw_i / 2
            ax2.text(tx, y0 + (ri + 0.5) * rh, val, fontproperties=fp(bld, 7.6 if ri == 0 else 7.2), color=tc, va="center", ha=ha)
            xc += cw_i

    draw_bottom_takeaway(ax2, "SW-DGM v4 在强串扰、多模型脉冲、拟真钙成像及 3 万尺度仿真中全面领先，奠定真实脑数据验证基础")
    out2 = SLIDES_DIR / "preview_cn_slide2_sim_results.png"
    fig2.savefig(out2, dpi=150)
    plt.close(fig2)
    print("Saved 1:1 Chinese visual previews:", out1, out2)


if __name__ == "__main__":
    s = load_pscan_summary()
    build_pptx_cn(s)
    render_cn_previews(s)
