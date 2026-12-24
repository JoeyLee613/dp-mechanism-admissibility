# -*- coding: utf-8 -*-
"""
论文统一出版级绘图风格（v8 restyle）
================================================================
面向中文期刊投稿与审稿人审美统一设计。全文所有图共用本模块，
以保证"同色同义、同字号同观感"。

核心问题与对策
--------------
问题：原始脚本各图画布宽 10~22 英寸、字号固定 12pt，导致
      · 各图"文字/画布"比例各不相同，全文观感杂乱；
      · 缩排到期刊通栏（≈17cm）后文字只剩约 4.6pt，远低于 7~8pt 的可读区间。
对策：**只归一化画布宽度**——把每张图的 figsize 等比缩放到统一宽度
      CANVAS_W_IN，字号则用固定的出版级数值。于是
        · 每张图的相对字重完全一致（同宽同字号）；
        · 成图缩到 17cm 通栏后，文字恰好落在 7.4~7.9pt。
      该方案不触碰任何 Text 的字号，避免了"rcParams 与显式字号被重复缩放"
      的陷阱，稳健且零副作用。

其它统一项
----------
· 字体：宋体(SimSun) 为主（其内嵌西文即 Times 风格，中西文统一），公式用 STIX
       不可将 Times New Roman / SimHei 置于列表首位：
         - Times New Roman 首位会使中文字形回退失效；
         - SimHei 西文字形为等宽，会把 "Skellam" 拉成 "Ske l l am"
· 配色：机制 5 色、算法 15 色全局固定（同色同义）
· 线框：细边框、浅灰虚线网格、刻度朝内、图内不设总标题
· 输出：统一 300 dpi、白底

用法
----
    import plot_style as PS
    PS.apply()                                  # 必须在任何 plot 之前
    sim.MECHANISM_COLORS[:] = PS.MECH_COLORS     # 覆盖配色常量
    sim.ALGO_COLORS[:] = PS.ALGO_COLORS
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.axes as maxes
import numpy as np
from matplotlib.colors import ListedColormap

# ============================================================
# 一、配色
# ============================================================

# 机制 5 色（顺序与 MECHANISM_NAMES 一致，低饱和、印刷友好）
MECH_COLORS = [
    '#3B6FB6',   # 拉普拉斯        蓝
    '#E39A3B',   # 高斯            琥珀
    '#3E9B7A',   # 离散高斯        青绿
    '#C0504D',   # Skellam         砖红
    '#8E6BAE',   # 截断拉普拉斯    紫
]
MECH_NAMES = ['拉普拉斯', '高斯', '离散高斯', 'Skellam', '截断拉普拉斯']
MECH_COLORS_D = dict(zip(MECH_NAMES, MECH_COLORS))
MECH_CMAP = ListedColormap(MECH_COLORS)

# 算法 15 色（顺序与 ALGO_LABELS 一致）
ALGO_COLORS = [
    '#9AA0A6',   # Random              灰
    '#3B6FB6',   # FixedLap            蓝
    '#8E6BAE',   # FixedTrLap          紫
    '#E39A3B',   # FixedGauss          琥珀
    '#C2699B',   # FixedSkellam        玫红
    '#7A8B3C',   # Dynamic-TrLap       橄榄
    '#3E9B7A',   # MapLookup           青绿
    '#A98467',   # ETC                 浅褐
    '#2B2B2B',   # UCB                 黑
    '#2E8B9E',   # SW-LinUCB           深青
    '#C0504D',   # LinUCB              朱红
    '#5B7C99',   # LinTS               蓝灰
    '#9B5DA6',   # DP-BayesTS          品紫
    '#5AA469',   # Continuous-Oracle   亮绿
    '#C9A227',   # Theoretical-Oracle  金
]

# 辅助色
GRID_COLOR = '#C9CDD2'
SPINE_COLOR = '#333333'
ANNOT_COLOR = '#B5443C'

# ============================================================
# 二、画布与字号规范
# ============================================================

# 统一画布宽度（英寸）。所有图等比缩放至此宽度。
CANVAS_W_IN = 14.0

# 出版级字号（在上述画布下）。成图缩到 17cm 通栏时约合 7.4~7.9pt。
FONT_SIZE = 15.5     # 正文/坐标轴标签
TITLE_SIZE = 16.5    # 子图标题
TICK_SIZE = 14.0     # 刻度
LEGEND_SIZE = 13.5   # 图例

DEFAULT_DPI = 300


def apply(canvas_w=CANVAS_W_IN):
    """应用统一风格。必须在任何绘图调用之前执行。"""
    global CANVAS_W_IN
    CANVAS_W_IN = canvas_w
    plt.rcParams.update({
        # --- 字体：宋体为主（其西文字形即 Times 风格），中西文统一 ---
        'font.family': 'serif',
        'font.serif': ['SimSun', 'Times New Roman', 'SimHei'],
        'mathtext.fontset': 'stix',
        'axes.unicode_minus': False,

        # --- 字号：固定出版级数值（不随图变化，保证全文字重一致）---
        'font.size': FONT_SIZE,
        'axes.titlesize': TITLE_SIZE,
        'axes.labelsize': FONT_SIZE,
        'xtick.labelsize': TICK_SIZE,
        'ytick.labelsize': TICK_SIZE,
        'legend.fontsize': LEGEND_SIZE,
        'figure.titlesize': TITLE_SIZE,

        # --- 线框：细边框、刻度朝内 ---
        'axes.linewidth': 0.8,
        'axes.edgecolor': SPINE_COLOR,
        'axes.labelcolor': '#1A1A1A',
        'axes.titlecolor': '#1A1A1A',
        'text.color': '#1A1A1A',
        'xtick.color': SPINE_COLOR,
        'ytick.color': SPINE_COLOR,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
        'xtick.top': False,
        'ytick.right': False,
        'lines.linewidth': 1.5,
        'lines.markersize': 4.2,
        'patch.linewidth': 0.7,

        # --- 网格：浅灰虚线 ---
        'axes.grid': False,
        'grid.color': GRID_COLOR,
        'grid.linewidth': 0.6,
        'grid.linestyle': '--',
        'grid.alpha': 0.85,

        # --- 图例：无边框 ---
        'legend.frameon': False,
        'legend.handlelength': 1.7,
        'legend.columnspacing': 1.0,
        'legend.labelspacing': 0.3,
        'legend.borderaxespad': 0.3,

        # --- 画布与输出 ---
        'figure.dpi': 110,
        'figure.facecolor': 'white',
        'figure.autolayout': False,
        'savefig.dpi': DEFAULT_DPI,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.03,
        'savefig.facecolor': 'white',
    })
    _install_patches()
    return plt.rcParams


# ============================================================
# 三、全局补丁
# ============================================================

_PATCHED = False


def _install_patches():
    """归一化画布宽度 + 统一网格/图例/标题样式。"""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    def _norm(fs):
        """等比缩放到统一画布宽度。"""
        if fs is None:
            return fs
        w, h = float(fs[0]), float(fs[1])
        k = CANVAS_W_IN / w
        return (CANVAS_W_IN, h * k)

    # ---- 1) 画布：统一宽度 ----
    _orig_subplots = plt.subplots
    _orig_figure = plt.figure

    def subplots(*a, **kw):
        fs = kw.get('figsize')
        if fs is not None:
            kw['figsize'] = _norm(fs)
        fig, ax = _orig_subplots(*a, **kw)
        fig.set_facecolor('white')
        return fig, ax

    def figure(*a, **kw):
        fs = kw.get('figsize')
        if fs is not None:
            kw['figsize'] = _norm(fs)
        fig = _orig_figure(*a, **kw)
        fig.set_facecolor('white')
        return fig

    plt.subplots = subplots
    plt.figure = figure

    # ---- 2) 保存：统一 300 dpi ----
    _orig_savefig = plt.savefig
    _orig_fig_savefig = matplotlib.figure.Figure.savefig

    def _savefig_kw(kw):
        kw['dpi'] = DEFAULT_DPI
        kw.setdefault('bbox_inches', 'tight')
        return kw

    def savefig(*a, **kw):
        return _orig_savefig(*a, **_savefig_kw(kw))

    def fig_savefig(self, *a, **kw):
        return _orig_fig_savefig(self, *a, **_savefig_kw(kw))

    plt.savefig = savefig
    matplotlib.figure.Figure.savefig = fig_savefig

    # ---- 3) 网格：统一浅灰虚线 ----
    _orig_grid = maxes.Axes.grid

    def grid(self, b=None, **kw):
        # 调用方显式关闭网格（b=False 或 visible=False）时不再套用统一样式
        if b is False or kw.get('visible') is False:
            kw.pop('visible', None)
            return _orig_grid(self, False)
        kw.setdefault('color', GRID_COLOR)
        kw.setdefault('linewidth', 0.6)
        kw.setdefault('linestyle', '--')
        kw.setdefault('alpha', 0.85)
        return _orig_grid(self, True, **kw)

    maxes.Axes.grid = grid

    # ---- 4) 标题：统一字号；单轴图不设图内标题（交由正文题注承担）----
    _orig_set_title = maxes.Axes.set_title

    def set_title(self, label, **kw):
        force = kw.pop('force_title', False)
        try:
            n_axes = len(self.figure.axes)
        except Exception:
            n_axes = 2
        if n_axes == 1 and not force:
            # 单轴图：图内标题与正文"图X …"题注重复，按投稿规范省略
            return None
        kw.setdefault('fontsize', TITLE_SIZE)
        kw.setdefault('fontweight', 'normal')
        kw.setdefault('pad', 6)
        if isinstance(label, str):
            label = label.strip()
        return _orig_set_title(self, label, **kw)

    maxes.Axes.set_title = set_title

    # ---- 5) 图例：统一无框；过小字号抬到可读下限 ----
    _orig_legend = maxes.Axes.legend

    def legend(self, *args, **kw):
        kw.setdefault('frameon', False)
        fs = kw.get('fontsize', LEGEND_SIZE)
        if isinstance(fs, (int, float)) and fs < LEGEND_SIZE:
            fs = LEGEND_SIZE
        kw['fontsize'] = fs
        return _orig_legend(self, *args, **kw)

    maxes.Axes.legend = legend


# ============================================================
# 四、子图标签与机制地图（保证所有地图样式一致）
# ============================================================

def panel_label(ax, letter, text=None, fontsize=None):
    """统一子图标签：(a) 复合效用-代理口径"""
    ttl = f'({letter}) {text}' if text else f'({letter})'
    ax.set_title(ttl, fontsize=fontsize or TITLE_SIZE)
    return ax


def pick_legend_loc(ax, prefer=('upper right', 'upper left', 'lower right', 'lower left',
                                'center right', 'center left'),
                    w_frac=0.50, h_frac=0.32):
    """按已绘数据的占用情况自动挑选最空的位置放图例，避免压住曲线。

    把坐标轴按图例大致尺寸划出若干候选矩形（四角 + 左右中部），统计全部
    曲线落入各矩形的数据点占比，返回占比最小的位置；prefer 的顺序用于
    平票时的优先级。
    """
    try:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        if not (x1 > x0 and y1 > y0):
            return prefer[0]
        W = x1 - x0
        H = y1 - y0
        w = w_frac * W
        h = h_frac * H
        mid_lo, mid_hi = y0 + 0.34 * H, y1 - 0.34 * H
        boxes = {
            'upper left':   (x0, x0 + w, y1 - h, y1),
            'upper right':  (x1 - w, x1, y1 - h, y1),
            'lower left':   (x0, x0 + w, y0, y0 + h),
            'lower right':  (x1 - w, x1, y0, y0 + h),
            'center right': (x1 - w, x1, mid_lo, mid_hi),
            'center left':  (x0, x0 + w, mid_lo, mid_hi),
        }
        boxes = {k: v for k, v in boxes.items() if k in prefer}
        curves = []
        for ln in ax.get_lines():
            xd = np.asarray(ln.get_xdata(), dtype=float)
            yd = np.asarray(ln.get_ydata(), dtype=float)
            if xd.size and yd.size == xd.size:
                curves.append((xd, yd))
        if not curves:
            return prefer[0]

        def occ(loc):
            xa, xb, ya, yb = boxes[loc]
            n_in = n_tot = 0
            for xd, yd in curves:
                m = np.isfinite(xd) & np.isfinite(yd)
                xd, yd = xd[m], yd[m]
                if xd.size == 0:
                    continue
                n_in += int(((xd >= xa) & (xd <= xb) & (yd >= ya) & (yd <= yb)).sum())
                n_tot += int(xd.size)
            return n_in / max(n_tot, 1)

        return min(prefer, key=occ)
    except Exception:
        return prefer[0]


def legend_below(ax, ncol=5, dy=-0.13, fontsize=None):
    """把图例整体移到坐标轴**下方**的轴外区域，彻底避免遮挡曲线/柱体。

    dy : 相对轴高的偏移（负值向下）。多曲线图（15 条算法）轴内任何位置都会
         压住数据，唯有移出绘图区才能根治。
    """
    return ax.legend(loc='upper center', bbox_to_anchor=(0.5, dy), ncol=ncol,
                     frameon=False, fontsize=fontsize or LEGEND_SIZE)


def legend_below_fig(fig, handles, labels, ncol=8, dy=-0.10, nrows=1, fontsize=None):
    """整图级"图底图例"：用于多子图共用一份图例。

    返回 (legend, 底部预留比例) —— 调用方据此设置 tight_layout 的 rect 下界。
    """
    leg = fig.legend(handles, labels, loc='lower center', ncol=ncol,
                     frameon=False, fontsize=fontsize or LEGEND_SIZE,
                     bbox_to_anchor=(0.5, dy))
    return leg


def nice_eps_ticks(eps_lo=0.05, eps_hi=2.5, n=50, step=0.2):
    """ε 轴取圆整刻度（0.2, 0.4, ...），返回 (索引, 标签)。"""
    vals = np.arange(np.ceil(eps_lo / step) * step, eps_hi + 1e-9, step)
    idx = [int(round((v - eps_lo) / (eps_hi - eps_lo) * (n - 1))) for v in vals]
    return idx, [f'{v:.1f}' for v in vals]


def nice_C_ticks(c_lo=1.0, c_hi=50000.0, n=50):
    """C 轴取 10 的幂次刻度，返回 (索引, 标签)。"""
    vals = [1, 10, 100, 1000, 10000]
    idx, lab = [], []
    for v in vals:
        if c_lo <= v <= c_hi:
            pos = np.log10(v / c_lo) / np.log10(c_hi / c_lo) * (n - 1)
            idx.append(int(round(pos)))
            lab.append(r'$10^{%d}$' % int(round(np.log10(v))))
    return idx, lab


def annotate_regions(ax, grid, names, min_area_frac=0.012, max_per_mech=1,
                     fontsize=None):
    """在机制地图各色块内直接标注机制名（免去读者对照图例）。

    只标注连通域面积占比 >= min_area_frac 的区域，按面积从大到小取
    前 max_per_mech 个，避免碎块标签互相遮挡。
    """
    try:
        from scipy import ndimage
    except Exception:
        return
    ny, nx = grid.shape
    total = ny * nx
    fontsize = fontsize or TITLE_SIZE
    for m in range(len(names)):
        mask = (grid == m)
        if mask.sum() < min_area_frac * total:
            continue
        lab, ncomp = ndimage.label(mask)
        if ncomp == 0:
            continue
        sizes = ndimage.sum(mask, lab, range(1, ncomp + 1))
        order = np.argsort(sizes)[::-1][:max_per_mech]
        for k in order:
            if sizes[k] < min_area_frac * total:
                continue
            cy, cx = ndimage.center_of_mass(mask, lab, k + 1)
            ax.text(cx, cy, names[m], ha='center', va='center',
                    fontsize=fontsize, color='white',
                    path_effects=_halo())


def _halo():
    """给地图内文字加描边，保证在任意底色上可读。"""
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=1.8, foreground='#00000066')]


def draw_mechanism_map(ax, grid, eps_lo=0.05, eps_hi=2.5, c_lo=1.0, c_hi=50000.0,
                       names=None, label_regions=True, eps_step=0.2,
                       xlabel='查询规模 $C$', ylabel=r'隐私预算 $\varepsilon$'):
    """统一风格的机制地图：柔和色块 + 白色分区线 + 区域内直标机制名。"""
    names = names or MECH_NAMES
    ny, nx = grid.shape
    ax.imshow(grid, origin='lower', aspect='auto', cmap=MECH_CMAP,
              vmin=-0.5, vmax=len(names) - 0.5, interpolation='nearest')

    # 白色分区线，让色块边界清晰锐利
    ax.contour(np.arange(nx), np.arange(ny), grid,
               levels=np.arange(0.5, len(names) - 0.6, 1.0),
               colors='white', linewidths=0.9, alpha=0.9)

    if label_regions:
        annotate_regions(ax, grid, names)

    xi, xl = nice_C_ticks(c_lo, c_hi, nx)
    ax.set_xticks(xi)
    ax.set_xticklabels(xl)
    yi, yl = nice_eps_ticks(eps_lo, eps_hi, ny, eps_step)
    ax.set_yticks(yi)
    ax.set_yticklabels(yl)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.grid(False)
    return ax
