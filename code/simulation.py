"""
v4 仿真脚本：面向差分隐私机制选择的上下文多臂老虎机自适应框架
====================================================================
v4 核心改动（对应审稿意见v4）：

1. 查询规模估计与数据脱钩（A2）：
   - PlannerScaleEstimator：对已发布值 |q̂| 做指数平滑（EWMA），初始 0（公开常数），
     属于历史 DP 发布的后处理；
   - DPHistScaleEstimator：真实数据场景使用一次性 ε₀=1.0 预算发布的 DP 直方图
     加公开阈值阈值插值，逐轮给出规模估计（后处理安全）；
   - 全部 runner 通过 _make_scale_est(seed) 接入，同一 seed 下各算法共享同一
     估计器实现（公平比较）。

2. 高斯/离散高斯精确标定（A3）：
   - 高斯：Balle-Wang 解析式 δ*(σ,ε)=Φ(1/(2σ)−εσ)−e^ε·Φ(−1/(2σ)−εσ)，二分求 σ，
     全 ε 范围有效（经典 √(2ln(1.25/δ))/ε 仅 ε≲1 有效）；
   - 离散高斯：实现真离散高斯采样器（逆 CDF），按尾部 hockey-stick 精确标定；
   - 机制地图 ε∈[0.05,2.5] 全程有效。

3. 新增无学习/简单学习基线（A1）：MapLookup（地图两行规则查表）与 ETC（探索-承诺），
   算法总数 13→15。

4. 异质机制误设实验（A1）：(a) Skellam λ 实际=10×理论（强隐私场景）；
   (b) 截断拉普拉斯实际通信=24 比特（标准场景）——理论查表失效、学习恢复的场景。

5. 分段计时基准（A4/A7）：上下文/选择/采样+奖励/更新 四段分别计时。

6. Oracle Skellam 蒙特卡洛统一为 1e5 样本并删除死代码（A7）；
   DP-BayesTS 先验与在线更新统一到同一 Welford 标准化框架（A6）。

15 种算法基线 × 13 个综合场景 + 专项实验
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import io
import time
from pathlib import Path
from scipy import stats
from scipy.stats import norm as sp_norm
from scipy.special import erfc as sp_erfc, ive as sp_ive
from scipy.optimize import brentq, minimize_scalar

# ============================================================
# 中文字体与全局设置（v8：统一由 plot_style 提供，见 plot_style.py）
# ============================================================
try:
    import plot_style as _PS
    _PS.apply()                       # 统一字体/配色/线框/字号/画布宽度
    _PS_AVAILABLE = True
except Exception as _e:               # 降级：保持可独立运行
    _PS_AVAILABLE = False
    print(f'[warn] plot_style 未生效（{_e}），回退默认样式')
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 12
    plt.rcParams['figure.figsize'] = (14, 8)
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['savefig.dpi'] = 200
    plt.rcParams['savefig.bbox'] = 'tight'

# 输出目录
PHOTO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'tables')
os.makedirs(PHOTO_DIR, exist_ok=True)

# 真实数据目录
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

# ============================================================
# 全局常量
# ============================================================
DELTA_F = 1           # 全局敏感度（已知系统参数）
DELTA = 1e-5          # (ε,δ)-DP的δ参数

MECHANISM_NAMES = ['拉普拉斯', '高斯', '离散高斯', 'Skellam', '截断拉普拉斯']
MECHANISM_COLORS = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63', '#9C27B0']
K = 5                 # 臂数
D_CONTEXT = 8         # 上下文特征维度

N_ROUNDS = 2000       # 每轮实验的轮次数
N_SEEDS = 15          # 随机种子数
ALPHA_PARAM_LIN = 1.0 # LinUCB/LinTS探索参数
B_TRUNC = 16           # 截断拉普拉斯截断范围
SIGMA_EST = 1.0       # 查询规模估计噪声标准差
COMM_BASE = 32.0      # 通信奖励归一化基准

# : Ridge正则化参数
RIDGE_LAMBDA = 0.1    # Ridge正则化强度

# : SW-LinUCB滑动窗口大小
SW_WINDOW = 500       # 滑动窗口大小

# DP-BayesTS参数
N_VIRTUAL = 15        # 虚拟观测数
PRIOR_STRENGTH = 3.0  # 先验强度
NOISE_VAR = 0.20      # DP-BayesTS似然噪声方差
THETA_PRIOR_VAR = 10.0 # θ先验方差

# 算法标签与颜色（15 个算法）
ALGO_LABELS = ['Random', 'FixedLap', 'FixedTrLap', 'FixedGauss', 'FixedSkellam',
               'Dynamic-TrLap', 'MapLookup', 'ETC', 'UCB', 'SW-LinUCB', 'LinUCB',
               'LinTS', 'DP-BayesTS', 'Continuous-Oracle', 'Theoretical-Oracle']
ALGO_COLORS = ['#9E9E9E', '#2196F3', '#9C27B0', '#FF9800', '#E040FB', '#795548',
               '#8D6E63', '#CDDC39', '#000000', '#FF5722', '#E91E63', '#4CAF50',
               '#00BCD4', '#FFC107', '#FFD700']

# v8：配色统一为 plot_style 的出版级调色板（同色同义，全文一致）
if _PS_AVAILABLE:
    MECHANISM_COLORS[:] = _PS.MECH_COLORS
    ALGO_COLORS[:] = _PS.ALGO_COLORS

# 隐私合规硬约束
DELTA_MAX = 1e-5

# 异质机制误设开关（默认关闭；仅在 6.x 异质误设实验中临时置位）
SKELLAM_MULT = 1.0        # Skellam 实际 λ = 理论 λ × SKELLAM_MULT（理论侧不受影响）
ACTUAL_TRLAP_COMM = None  # 截断拉普拉斯实际通信比特（None=与理论一致）


class PlannerScaleEstimator:
    """查询规模估计器（数据无关）：对已发布值 |q̂| 做指数平滑。

    初始值为公开常数 0；每轮 update 使用上一轮发布值（DP 发布的后处理），
    满足假设 1' 的"上下文仅依赖公开元数据与历史 DP 发布"要求。
    """

    def __init__(self, lam=0.2):
        self.lam = lam
        self.value = 0.0
        self._t = 0

    def current(self):
        self._t += 1
        return self.value

    def update(self, release_value):
        self.value = (1.0 - self.lam) * self.value + self.lam * abs(release_value)


class DPHistScaleEstimator:
    """一次性 DP 直方图 + 公开阈值的查询规模估计（真实数据场景）。

    以 ε₀ 预算对属性直方图做一次 Laplace 发布，其后逐轮以公开阈值 τ_t
    在噪声直方图上线性插值得到规模估计——均为 DP 输出的后处理。
    同一 seed 下直方图噪声相同，保证各算法面对同一估计器实现。
    """

    def __init__(self, data, thresholds, eps0=1.0, seed=0, n_bins=64):
        rng = np.random.RandomState(seed + 1000)
        lo, hi = float(np.min(data)), float(np.max(data))
        counts, edges = np.histogram(data, bins=n_bins, range=(lo, hi))
        noisy = np.maximum(counts + rng.laplace(0.0, 1.0 / eps0, size=n_bins), 0.0)
        self.edges = edges
        self.cum = np.concatenate([[0.0], np.cumsum(noisy)])
        self.total = float(self.cum[-1])
        self._t = 0
        tau = np.asarray(thresholds, dtype=float)
        width = self.edges[-1] - self.edges[0]
        pos = np.clip((tau - self.edges[0]) / max(width, 1e-9), 0.0, 1.0) * (len(edges) - 1)
        idx = np.clip(np.floor(pos).astype(int), 0, len(self.cum) - 2)
        frac = pos - idx
        F = (self.cum[idx] + frac * (self.cum[idx + 1] - self.cum[idx])) / max(self.total, 1e-9)
        self.estimates = np.maximum(self.total * (1.0 - np.clip(F, 0.0, 1.0)), 0.0)

    def current(self):
        val = float(self.estimates[min(self._t, len(self.estimates) - 1)])
        self._t += 1
        return val

    def update(self, release_value):
        pass


_ACTIVE_SCALE_FACTORY = None
# 上下文估计器变体标签：参与结果缓存的签名，避免"换了估计器却命中旧缓存"
VARIANT = 'base'


def _make_scale_est(seed):
    if _ACTIVE_SCALE_FACTORY is None:
        return PlannerScaleEstimator(0.2)
    return _ACTIVE_SCALE_FACTORY(seed)


def released_value(q, mech_idx, noise):
    """发布值：量化机制（离散高斯、Skellam）为 ⌊q+1/2⌋+Z，其余为 q+Z（3.2 节）"""
    if mech_idx in (2, 3):
        return np.floor(q + 0.5) + noise
    return q + noise


def compute_B_min(epsilon):
    """截断拉普拉斯合法性**充分条件**：B_min = Δf·(1 + ln(1/δ_max)/ε)（命题 1）。

    公共支撑上似然比 ≤ e^{Δf/b}=e^ε，独占边界区泄露 ≤ e^{-(B-Δf)/b}，
    令其 ≤ δ_max 即得闭式充分条件（无需求根，用于快速硬屏蔽）。

    M9 核校注记（`08_核校报告/M9_参考文献核校.md` 第 2 项）：
    本式**并非 Holohan et al. (JPC 2020) 的定理**，该文中不存在此式；
    它是本项目自行推导的*充分*边界，应作为本文命题引用，不得标注为文献结论。
    """
    return DELTA_F * (1.0 + np.log(1.0 / DELTA_MAX) / epsilon)


def compute_B_star(epsilon):
    """截断拉普拉斯**精确最小合法**截断参数 B*（sim 修正，命题 1'）。

    重归一化截断拉普拉斯在相邻查询 q'=q+Δf 下的不可回避独占质量
        δ*(B) = e^{-B/b}(e^{Δf/b} − 1) / [2(1 − e^{-B/b})],   b = Δf/ε
    （v5 误写为 (e^{-B/b} − e^{-(B+Δf)/b})/2 且声称重归一化因子相消，两者均错）。
    令 δ*(B) = δ_max 解得
        B* = (Δf/ε)·ln( (e^ε − 1 + 2δ_max) / (2δ_max) )。
    B* ≤ B_min，且为精确阈值（hockey-stick 数值积分已交叉验证）。

    M9 核校注记（`08_核校报告/M9_参考文献核校.md` 第 2 项）：
    Holohan et al. 的参数化是「给定支撑 [l,u] 求最小尺度 b」，其最小量是 b*（尺度），
    与本处的 B*（固定 b=Δf/ε 下的最小支撑界）是同一机制族的**不同参数象限**，b* ≠ B*。
    本式应表述为「依 Holohan et al. (JPC 2020) Def 3.1 的有界拉普拉斯密度，在 b=Δf/ε、
    对称支撑 [−B,B] 下由 hockey-stick 判据解出的最小支撑界（本文推导）」，
    **不得标注为 "Holohan 定理"**。
    """
    b = DELTA_F / epsilon
    return b * np.log((np.exp(epsilon) - 1.0 + 2.0 * DELTA_MAX) / (2.0 * DELTA_MAX))

# Oracle调试开关
DEBUG_ORACLE = False  # 设为True时打印Oracle详细调试信息

# : 梯度误设偏差因子
BIAS_FACTORS = [1.0, 1.1, 1.2, 1.3, 1.5, 2.0]

# : 超参数敏感性扫描范围
HP_ALPHA_VALUES = [0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0]
HP_RIDGE_VALUES = [0.01, 0.05, 0.1, 0.5, 1.0]
HP_SW_WINDOW_VALUES = [100, 200, 500, 1000, 1500]


# ============================================================
# Skellam 机制的 (ε,δ)-DP 参数化（sim 修正：事件级 hockey-stick 判据）
# ============================================================
#
# v5 采用逐点判据 I_0(2λ)/I_1(2λ) ≤ e^ε 标定 Skellam，并断言其事件级泄漏存在
# 与 λ 无关的下界 e^ε−1、因而不合规。该论证方向错误（审稿意见 sim F1）：
#   * 逐点判据只是 g(k−1)/g(k) 在 k=1（最宽松格点）处的取值，不是 DP 判据；
#   * 正确的 (ε,δ)-DP 由 hockey-stick 散度决定
#         δ(λ,ε) = max{ Σ_j [g(j) − e^ε g(j−1)]_+, Σ_j [g(j−1) − e^ε g(j)]_+ }
#     敏感度 1（相邻查询平移 1 个格点，取自邻接数据集的最坏情形）。
#   * 数值上 δ(λ,ε) 关于 λ 单调递减、当 λ→∞ 趋于 0（中心极限定理与 RDP 文献[4]一致），
#     故 Skellam 在固定 δ_max 下**存在**合法参数，机制库应含 Skellam。
# 精确定标：对给定 ε 二分求最小 λ 使 δ(λ,ε) ≤ δ_max。
# 大 λ（ε ≲ 0.01 的全局预算区）改用格点高斯闭式（误差 O(λ^{−1/2})，λ≥1e5 时 <0.3%，
# 并乘 1.02 安全系数），以回避不可行的超宽网格。

_SKELLAM_LAMBDA_CACHE = {}
_SKELLAM_EXACT_LAM_MAX = 5.0e4      # 超过此 λ 改用高斯格点闭式


def skellam_hs_delta(lam, eps, nsig=9.0, pad=80):
    """Skellam(λ,λ) 敏感度 1 的事件级 hockey-stick 泄漏量（精确数值）。

    δ(λ,ε) = max( E_ε(P||Q), E_ε(Q||P) )，Q 为 P 平移 1 个格点。
    """
    lam = float(lam)
    if lam <= 0:
        return 0.0
    if lam > _SKELLAM_EXACT_LAM_MAX:
        return float(_skellam_gauss_delta(lam, eps))
    x = 2.0 * lam
    hi = int(np.ceil(2.0 * lam + nsig * np.sqrt(2.0 * lam) + pad))
    k = np.arange(-hi, hi + 1)
    g = sp_ive(np.abs(k), x)
    s = g.sum()
    if not np.isfinite(s) or s <= 0:
        return float('nan')
    g = g / s
    gp = np.concatenate([[0.0], g[:-1]])       # g(j-1)
    fwd = float(np.sum(np.maximum(0.0, g - np.exp(eps) * gp)))
    rev = float(np.sum(np.maximum(0.0, gp - np.exp(eps) * g)))
    return max(fwd, rev)


def _skellam_gauss_delta(lam, eps):
    """Skellam 的格点高斯近似 δ：σ²=2λ 的连续高斯机制（敏感度 1）的精确 δ。"""
    s = np.sqrt(2.0 * lam)
    return float(sp_norm.cdf(1.0 / (2.0 * s) - eps * s)
                 - np.exp(eps) * sp_norm.cdf(-1.0 / (2.0 * s) - eps * s))


def _lam_min_exact(eps, delta):
    """二分求最小 λ ∈ (0, 5e4] 使精确 δ(λ,ε) ≤ delta。"""
    lo, hi = 1e-4, _SKELLAM_EXACT_LAM_MAX
    if skellam_hs_delta(hi, eps) > delta:
        return float('nan')     # 该 eps 需要更大 λ，交给高斯闭式
    for _ in range(70):
        mid = np.sqrt(lo * hi)
        if skellam_hs_delta(mid, eps) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def _lam_min_gauss(eps, delta):
    """大 λ 区：以格点高斯闭式求最小 λ（乘 1.02 安全系数保证保守）。"""
    lo, hi = 1e-3, 1e12
    for _ in range(300):
        mid = np.sqrt(lo * hi)
        if _skellam_gauss_delta(mid, eps) > delta:
            lo = mid
        else:
            hi = mid
    return 1.02 * hi


def get_correct_skellam_lambda(eps, delta=DELTA):
    """Skellam 在 (ε,δ)-DP 口径下的最小合法 λ（事件级判据，带缓存）。"""
    key = (round(float(eps), 6), round(float(delta), 15))
    if key not in _SKELLAM_LAMBDA_CACHE:
        lam = _lam_min_exact(eps, delta)
        if not np.isfinite(lam):
            lam = _lam_min_gauss(eps, delta)
        _SKELLAM_LAMBDA_CACHE[key] = float(lam)
    return _SKELLAM_LAMBDA_CACHE[key]


def var_skellam(delta_f, epsilon):
    """Skellam机制方差: Var = 2λ（λ按事件级 (ε,δ)-DP 判据标定）"""
    lam = get_correct_skellam_lambda(epsilon)
    return delta_f * 2 * lam


def sample_skellam(delta_f, epsilon, size=1):
    """从Skellam机制采样（λ 乘全局误设开关 SKELLAM_MULT，默认 1；理论侧不受影响）"""
    lam = get_correct_skellam_lambda(epsilon) * delta_f * SKELLAM_MULT
    x1 = np.random.poisson(lam, size=size)
    x2 = np.random.poisson(lam, size=size)
    return x1 - x2


# ============================================================
# Skellam 期望效用（Oracle 专用；精确格点求和 + 大 λ 高斯闭式）
# ============================================================

_skellam_util_cache = {}
_skellam_pmf_cache = {}


def _skellam_pmf(lam):
    key = round(float(lam), 3)
    if key not in _skellam_pmf_cache:
        hi = int(np.ceil(2.0 * lam + 10.0 * np.sqrt(2.0 * lam) + 60))
        k = np.arange(-hi, hi + 1)
        g = sp_ive(np.abs(k), 2.0 * lam)
        _skellam_pmf_cache[key] = (k, g / g.sum())
    return _skellam_pmf_cache[key]


def _skellam_mc_expected_utility(eps_t, s_min, n_mc=None):
    """Skellam 机制期望效用 E[exp(−|X|/s)]。

    λ ≤ 200：在 Skellam 质量函数上**精确求和**（按 λ 缓存 pmf，结果按 (λ,s) 缓存）；
    λ > 200：格点高斯闭式 exp(σ²/(2s²))·erfc(σ/(√2 s))，σ=√(2λ)，误差可忽略。
    """
    lam = get_correct_skellam_lambda(eps_t) * DELTA_F
    if lam < 1e-10:
        return 0.999
    if lam > 200.0:
        sig = np.sqrt(2.0 * lam)
        ratio = sig / (np.sqrt(2.0) * s_min)
        if ratio > 20:
            return max(0.001, min(0.999, float(1.0 / (np.sqrt(np.pi) * ratio))))
        return max(0.001, min(0.999,
                   float(np.exp(sig ** 2 / (2.0 * s_min ** 2)) * sp_erfc(ratio))))
    key = (round(lam, 3), round(float(s_min), 4))
    if key not in _skellam_util_cache:
        k, g = _skellam_pmf(lam)
        val = float(np.sum(g * np.exp(-np.abs(k) / s_min)))
        _skellam_util_cache[key] = max(0.001, min(0.999, val))
    return _skellam_util_cache[key]


# ============================================================
# 高斯/离散高斯的 (ε,δ)-DP 精确数值标定（A3）
# ============================================================

_gauss_sigma_cache = {}


def calibrate_gaussian_sigma(epsilon, delta):
    """高斯机制精确标定（Balle-Wang 解析式）：
    δ*(σ,ε) = Φ(1/(2σ) − εσ) − e^ε·Φ(−1/(2σ) − εσ)，二分求最小 σ 使 δ*≤δ。
    经典闭式 √(2ln(1.25/δ))/ε 对 ε∈(0,1) **有效但次优**（它是充分条件，不是错误结论）；
    M9 核校后修正措辞：ε 增大时它与论文 Theorem 4 的下界 Δ/√(2ε) 量级偏差迅速放大，
    原写「ε>1 时失效」不准确。"""
    key = (round(float(epsilon), 6), round(float(delta), 12))
    if key in _gauss_sigma_cache:
        return _gauss_sigma_cache[key]

    def dstar(sig):
        return (sp_norm.cdf(1.0 / (2.0 * sig) - epsilon * sig)
                - np.exp(epsilon) * sp_norm.cdf(-1.0 / (2.0 * sig) - epsilon * sig))

    lo, hi = 1e-3, 1e4
    for _ in range(200):
        mid = float(np.sqrt(lo * hi))
        if dstar(mid) > delta:
            lo = mid
        else:
            hi = mid
    _gauss_sigma_cache[key] = hi
    return hi


_dg_sigma_cache = {}


def _dg_hockey_delta(sig, epsilon, L=None):
    """离散高斯 Z~DG(σ)、敏感度 1 的 hockey-stick：
    δ(σ,ε) = sup_t [P(Z≥t) − e^ε·P(Z≥t+1)]（对称分布，单侧即双侧）"""
    if L is None:
        L = int(40 * sig + 2000)
    ks = np.arange(-L, L + 1)
    logp = -ks ** 2 / (2.0 * sig ** 2)
    pmf = np.exp(logp - logp.max())
    pmf /= pmf.sum()
    tail = np.concatenate([np.cumsum(pmf[::-1])[::-1], [0.0]])  # tail[t]=P(Z≥t), t 从 -L 起
    idx = np.arange(len(tail) - 1)
    d = tail[idx] - np.exp(epsilon) * tail[idx + 1]
    return float(max(d.max(), 0.0))


def calibrate_dg_sigma(epsilon, delta):
    """真离散高斯（敏感度 1）的 (ε,δ)-DP 标定：二分求 σ 使 δ(σ,ε)≤δ"""
    key = (round(float(epsilon), 6), round(float(delta), 12))
    if key in _dg_sigma_cache:
        return _dg_sigma_cache[key]
    lo, hi = 1e-2, 1e4
    for _ in range(120):
        mid = float(np.sqrt(lo * hi))
        if _dg_hockey_delta(mid, epsilon) > delta:
            lo = mid
        else:
            hi = mid
    _dg_sigma_cache[key] = hi
    return hi


# ============================================================
# 五种DP机制的方差函数
# ============================================================

def var_laplace(delta_f, epsilon):
    """拉普拉斯机制方差: Var = 2(Δf/ε)²"""
    return 2.0 * (delta_f / epsilon) ** 2


def var_gaussian(delta_f, epsilon, delta):
    """高斯机制方差: Var = σ²，σ 由 Balle-Wang 精确标定（全 ε 范围）"""
    return calibrate_gaussian_sigma(epsilon, delta) ** 2 * (delta_f ** 2)


def var_discrete_gaussian(delta_f, epsilon, delta):
    """真离散高斯方差：σ²（σ 充分大时与连续高斯一致，相对误差 O(e^{-1/σ²})）"""
    return calibrate_dg_sigma(epsilon, delta) ** 2 * (delta_f ** 2)


def var_truncated_laplace(delta_f, epsilon, B):
    """截断拉普拉斯（重归一化截断噪声）方差精确式：
    Var = b²·[2 - e^{-B/b}((B/b)² + 2B/b + 2)] / (1 - e^{-B/b})"""
    b = delta_f / epsilon
    x = B / b
    if x >= 700:
        return 2.0 * b ** 2
    return b ** 2 * (2.0 - np.exp(-x) * (x * x + 2.0 * x + 2.0)) / (1.0 - np.exp(-x))


# ============================================================
# 噪声采样函数
# ============================================================

def sample_laplace(delta_f, epsilon, size=1):
    b = delta_f / epsilon
    return np.random.laplace(0, b, size=size)


def sample_gaussian(delta_f, epsilon, delta, size=1):
    # v3：Balle-Wang 精确标定（全 ε 范围有效），替代仅在 ε≲1 成立的经典闭式
    sigma_g = calibrate_gaussian_sigma(epsilon, delta) * delta_f
    return np.random.normal(0, sigma_g, size=size)


_dg_cdf_cache = {}


def _dg_cdf_arrays(sigma):
    key = round(float(sigma), 4)
    if key in _dg_cdf_cache:
        return _dg_cdf_cache[key]
    L = int(40 * sigma + 2000)
    ks = np.arange(-L, L + 1)
    logp = -ks ** 2 / (2.0 * sigma ** 2)
    pmf = np.exp(logp - logp.max())
    pmf /= pmf.sum()
    cdf = np.cumsum(pmf)
    cdf /= cdf[-1]
    _dg_cdf_cache[key] = (ks, cdf)
    return _dg_cdf_cache[key]


def sample_discrete_gaussian(delta_f, epsilon, delta, size=1):
    # v3：真离散高斯（Canonne 等[3]），逆 CDF 采样；替代此前的"取整连续高斯"
    sigma = calibrate_dg_sigma(epsilon, delta) * delta_f
    ks, cdf = _dg_cdf_arrays(sigma)
    u = np.random.uniform(0.0, 1.0, size=size)
    idx = np.searchsorted(cdf, u)
    idx = np.clip(idx, 0, len(ks) - 1)
    return ks[idx].astype(int)


def sample_truncated_laplace(delta_f, epsilon, B, size=1):
    b = delta_f / epsilon
    u = np.random.uniform(0, 1, size=size)
    u_mapped = 2.0 * u - 1.0
    sign = np.sign(u_mapped)
    u_abs = np.abs(u_mapped)
    cdf_B = 1.0 - np.exp(-B / b)
    x = -b * np.log(1.0 - u_abs * cdf_B)
    return sign * x


def sample_noise(mechanism_idx, delta_f, epsilon, delta, B=None, size=1):
    if B is None:
        B = B_TRUNC
    if mechanism_idx == 0:
        return sample_laplace(delta_f, epsilon, size)
    elif mechanism_idx == 1:
        return sample_gaussian(delta_f, epsilon, delta, size)
    elif mechanism_idx == 2:
        return sample_discrete_gaussian(delta_f, epsilon, delta, size)
    elif mechanism_idx == 3:
        return sample_skellam(delta_f, epsilon, size)
    else:
        return sample_truncated_laplace(delta_f, epsilon, B, size)


# ============================================================
# : 模型误设有偏噪声采样
# ============================================================

def sample_noise_biased(mechanism_idx, delta_f, epsilon, delta, B=None, size=1, bias=1.2):
    """采样带偏的噪声（标准差为理论值的√bias倍，方差偏大bias倍）"""
    noise = sample_noise(mechanism_idx, delta_f, epsilon, delta, B, size)
    return noise * np.sqrt(bias)


# ============================================================
# 通信开销函数
# ============================================================

def get_comm_bits(epsilon, delta, B=None, actual=False):
    # actual=True 表示发布侧的真实通信开销（异质误设实验 b 中被置为 24 比特）；
    # 理论侧（Oracle/地图/查表基线）使用 actual=False 的 believed 值。
    if B is None:
        B = B_TRUNC
    lap_bits = 32
    gauss_bits = 32
    dg_bits = 16
    skellam_bits = 16
    trlap_bits = int(np.ceil(np.log2(2 * B + 1))) if B > 0 else 1
    if actual and ACTUAL_TRLAP_COMM is not None:
        trlap_bits = ACTUAL_TRLAP_COMM
    return [lap_bits, gauss_bits, dg_bits, skellam_bits, trlap_bits]


def get_comm_reward(comm_bits):
    return [1.0 - b / COMM_BASE for b in comm_bits]


# ============================================================
# : 去理论化奖励函数（核心改进 - 移除σ_min依赖）
# ============================================================

def compute_reward(noise_eval, c_est, epsilon, delta, alpha, mech_idx, B=None):
    """
    去理论化奖励函数（v2：评估样本口径）
    r_t = α·exp(-|z'_t| / max(Ĉ_t+1, Δf)) + (1-α)·(1 - comm(mech)/32)
    其中 z'_t 为从所选机制噪声分布独立采样的评估样本（不发布、不进入输出），
    Ĉ_t 为公开的查询规模估计（查询优化器基数估计模型，见 4.1 节与假设 1）。
    奖励不依赖真实查询结果 q_t 或任何臂理论噪声参数，保证机制选择状态
    与数据集独立（3.3/3.6 节）。
    """
    comm_bits = get_comm_bits(epsilon, delta, B, actual=True)
    comm_reward = get_comm_reward(comm_bits)[mech_idx]

    denom = max(abs(c_est) + 1.0, DELTA_F)
    util_reward = np.exp(-abs(noise_eval) / denom)

    return alpha * util_reward + (1 - alpha) * comm_reward


# ============================================================
# : 理论期望奖励（Oracle专用 - 使用σ_min归一化用于机制比较）
# ============================================================

def theoretical_util_reward_v19(mech_idx, eps_t, denom, delta=DELTA, B=None):
    """
    Oracle专用理论期望效用 E[exp(-|z|/denom)]，denom=max(|q_t|+1,Delta_f)，
    与实际采样奖励函数 compute_reward 口径完全一致；非法机制返回 0（不参与比较）。
    """
    if B is None:
        B = B_TRUNC
    if mech_idx == 0:  # Laplace: E = denom/(b+denom)
        b = DELTA_F / eps_t
        return max(0.001, min(0.999, denom / (b + denom)))
    elif mech_idx == 1:  # Gaussian（Balle-Wang 精确标定）
        sigma_g = calibrate_gaussian_sigma(eps_t, delta) * DELTA_F
        if sigma_g < 1e-10:
            return 0.001
        ratio = sigma_g / (np.sqrt(2) * denom)
        if ratio > 20:
            return 1.0 / (np.sqrt(np.pi) * ratio) * (1.0 - 1.0 / (2.0 * ratio**2))
        result = np.exp(sigma_g**2 / (2 * denom**2)) * sp_erfc(ratio)
        return max(0.001, min(0.999, result))
    elif mech_idx == 2:  # 真离散高斯（σ 充分大时与连续高斯一致，按连续公式近似）
        sigma_g = calibrate_dg_sigma(eps_t, delta) * DELTA_F
        if sigma_g < 1e-10:
            return 0.001
        ratio = sigma_g / (np.sqrt(2) * denom)
        if ratio > 20:
            return 1.0 / (np.sqrt(np.pi) * ratio) * (1.0 - 1.0 / (2.0 * ratio**2))
        result = np.exp(sigma_g**2 / (2 * denom**2)) * sp_erfc(ratio)
        return max(0.001, min(0.999, result))
    elif mech_idx == 3:  # Skellam: Monte Carlo（1e5 样本，按 (ε,s) 缓存）
        lam = get_correct_skellam_lambda(eps_t) * DELTA_F
        if lam < 1e-10:
            return 0.999
        return _skellam_mc_expected_utility(eps_t, denom)
    elif mech_idx == 4:  # 截断拉普拉斯：精确期望效用（截断指数分布）
        if not is_trlap_legal(eps_t, B):
            return 0.0
        b = DELTA_F / eps_t
        cdf_B = 1.0 - np.exp(-B / b)
        if cdf_B < 1e-12:
            return 0.999
        val = (denom / (b + denom)) * (1.0 - np.exp(-B / b - B / denom)) / cdf_B
        return max(0.001, min(0.999, val))
    return 0.5


def theoretical_reward_v19(mech_idx, eps_t, alpha, denom, delta=DELTA, B=None):
    """Oracle专用理论期望复合奖励（与实际奖励口径一致）"""
    if B is None:
        B = B_TRUNC
    r_util = theoretical_util_reward_v19(mech_idx, eps_t, denom, delta, B)
    if r_util <= 0.0:
        return 0.0
    comm_bits = get_comm_bits(eps_t, delta, B)
    r_comm = get_comm_reward(comm_bits)[mech_idx]
    return alpha * r_util + (1 - alpha) * r_comm


# : 兼容别名
# （原文件在此处重复定义了第二个 theoretical_reward_v19，函数体与上方完全相同、
#  只是覆盖了自己，属噪声；已删除以保证单一实现，见 M1 修复记录。）
theoretical_util_reward_v17 = theoretical_util_reward_v19
theoretical_reward_v17 = theoretical_reward_v19


# ============================================================
# : 累积遗憾计算
# ============================================================

def compute_cumulative_regret(rewards, oracle_rewards):
    """计算累积遗憾: R_T = Σ (r*_t - r_t)"""
    return np.cumsum(oracle_rewards - rewards)


def compute_oracle_rewards(qc, eps, alphas_arr, delta, n_rounds, n_seeds, B=None):
    """
    以 Continuous-Oracle（逐轮联合最优（机制, B））的采样奖励作为遗憾比较基准。
    相比固定 B 的 Theoretical-Oracle，该基准在合法域翻转场景下仍保持最优，避免"负遗憾"。
    """
    rew, _ = run_continuous_oracle(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    return rew

# ============================================================
# 查询规模估计与上下文构建 + Welford归一化
# ============================================================


def build_context(C_est, eps_t):
    """
    8维多项式上下文特征向量。
    x = [1, log(C+1), ε, 1/ε, log(C+1)/ε, log²(C+1), 1/ε², log(C+1)/ε²]
    """
    log_term = np.log(C_est + 1)
    inv_eps = 1.0 / eps_t
    return np.array([
        1.0,
        log_term,
        eps_t,
        inv_eps,
        log_term * inv_eps,
        log_term ** 2,
        inv_eps ** 2,
        log_term * inv_eps ** 2
    ])


class FeatureNormalizer:
    """在线特征归一化（Welford算法）"""
    def __init__(self, d):
        self.d = d
        self.n = 0
        self.mean = np.zeros(d)
        self.M2 = np.zeros(d)
        self.std = np.ones(d)

    def update_and_normalize(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2

        if self.n > 1:
            variance = self.M2 / (self.n - 1)
            self.std = np.sqrt(np.maximum(variance, 1e-10))

        x_norm = (x - self.mean) / (self.std + 1e-8)
        x_norm[0] = 1.0  # 保持截距项不变
        return x_norm


# ============================================================
# 隐私合规检查辅助函数
# ============================================================

def is_trlap_legal(epsilon, B=None):
    """截断拉普拉斯合法性判据（sim）：B ≥ B*（精确最小合法截断参数）。"""
    if B is None:
        B = B_TRUNC
    return B >= compute_B_star(epsilon)


# ============================================================
# Woodbury高效矩阵求逆更新
# ============================================================

def woodbury_update(A_inv, x):
    Ax = A_inv @ x
    denom = 1.0 + x @ Ax
    if abs(denom) < 1e-12:
        return A_inv
    return A_inv - np.outer(Ax, Ax) / denom


# ============================================================
# MAB 算法实现（无硬重置 + 评估样本奖励）
# 注意：所有 MAB 算法均无硬重置机制
# ============================================================


# ============================================================
# : 隐私合规硬屏蔽（所有算法仅选择满足 (eps,delta)-DP 的合法机制）
# ============================================================

def legal_arm_mask(eps_t, B=None):
    """返回 K 维布尔数组：当前 eps 下合法的臂（截断拉普拉斯需满足 B >= B_min）"""
    if B is None:
        B = B_TRUNC
    mask = np.ones(K, dtype=bool)
    if not is_trlap_legal(eps_t, B):
        mask[4] = False
    return mask


def _make_sampler(bias):
    """根据是否模型误设返回对应的噪声采样函数"""
    if bias is not None:
        return lambda a, df, e, dlt, Bv, s=1: sample_noise_biased(a, df, e, dlt, Bv, size=s, bias=bias)
    return sample_noise

def run_random(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None, bias=None):
    """算法1: Random - 仅在合法机制中等概率随机选择"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = epsilons[t]
            legal = np.where(legal_arm_mask(eps_t, B))[0]
            chosen_arm = int(np.random.choice(legal))
            noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            scale_est.update(released_value(query_counts[t], chosen_arm, noise))
            C_est = scale_est.current()
            noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            all_rewards[seed, t] = compute_reward(
                noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B)
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections


def run_fixed_laplace(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None):
    """算法2: FixedLap - 固定拉普拉斯机制"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = epsilons[t]
            noise = sample_laplace(DELTA_F, eps_t, size=1)[0]
            scale_est.update(released_value(query_counts[t], 0, noise))
            C_est = scale_est.current()
            noise_eval = sample_laplace(DELTA_F, eps_t, size=1)[0]
            all_rewards[seed, t] = compute_reward(
                noise_eval, C_est, eps_t, delta, alphas[t], 0, B)
            all_selections[seed, t] = 0
    return all_rewards, all_selections


def run_fixed_trlap(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None):
    """算法3: FixedTrLap - 固定截断拉普拉斯 (B=2)"""
    if B is None:
        B = B_TRUNC
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = epsilons[t]
            C_est = scale_est.current()
            if is_trlap_legal(eps_t, B):
                noise = sample_truncated_laplace(DELTA_F, eps_t, B, size=1)[0]
                scale_est.update(released_value(query_counts[t], 4, noise))
                noise_eval = sample_truncated_laplace(DELTA_F, eps_t, B, size=1)[0]
                all_rewards[seed, t] = compute_reward(
                    noise_eval, C_est, eps_t, delta, alphas[t], 4, B)
                all_selections[seed, t] = 4
            else:
                noise = sample_laplace(DELTA_F, eps_t, size=1)[0]
                scale_est.update(released_value(query_counts[t], 0, noise))
                noise_eval = sample_laplace(DELTA_F, eps_t, size=1)[0]
                all_rewards[seed, t] = compute_reward(
                    noise_eval, C_est, eps_t, delta, alphas[t], 0, B)
                all_selections[seed, t] = 0
    return all_rewards, all_selections


def run_dynamic_trlap(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None):
    """算法4: Dynamic-TrLap - 自适应截断拉普拉斯基线"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = epsilons[t]
            B_min = compute_B_star(eps_t)
            B_adapt = max(B_TRUNC, B_min)
            noise = sample_truncated_laplace(DELTA_F, eps_t, B_adapt, size=1)[0]
            scale_est.update(released_value(query_counts[t], 4, noise))
            C_est = scale_est.current()
            noise_eval = sample_truncated_laplace(DELTA_F, eps_t, B_adapt, size=1)[0]
            all_rewards[seed, t] = compute_reward(
                noise_eval, C_est, eps_t, delta, alphas[t], 4, B_adapt)
            all_selections[seed, t] = 4
    return all_rewards, all_selections


def run_fixed_gauss(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None, bias=None):
    """固定高斯机制基线（(ε,δ)-DP）"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            C_est = scale_est.current()
            noise = sampler(1, DELTA_F, epsilons[t], delta, B, 1)[0]
            scale_est.update(released_value(query_counts[t], 1, noise))
            noise_eval = sampler(1, DELTA_F, epsilons[t], delta, B, 1)[0]
            all_rewards[seed, t] = compute_reward(noise_eval, C_est, epsilons[t], delta, alphas[t], 1, B)
            all_selections[seed, t] = 1
    return all_rewards, all_selections


def run_fixed_skellam(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None, bias=None):
    """固定Skellam机制基线（纯 ε-DP）"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            C_est = scale_est.current()
            noise = sampler(3, DELTA_F, epsilons[t], delta, B, 1)[0]
            scale_est.update(released_value(query_counts[t], 3, noise))
            noise_eval = sampler(3, DELTA_F, epsilons[t], delta, B, 1)[0]
            all_rewards[seed, t] = compute_reward(noise_eval, C_est, epsilons[t], delta, alphas[t], 3, B)
            all_selections[seed, t] = 3
    return all_rewards, all_selections


def run_map_lookup(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None, bias=None):
    """MapLookup：无学习两行规则查表基线（地图的粗阈值化）。
    规则：Ĉ_t ≤ 10 → Skellam；否则 TrLap(B_min)（恒合法）。
    仅使用公开元数据，满足定理 1 前提；不进行任何在线学习。"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = epsilons[t]
            C_est = scale_est.current()
            if C_est <= 10.0:
                arm, B_eff = 3, None
            else:
                arm, B_eff = 4, max(compute_B_star(eps_t), 0.1)
            noise = sampler(arm, DELTA_F, eps_t, delta, B_eff, 1)[0]
            scale_est.update(released_value(query_counts[t], arm, noise))
            noise_eval = sampler(arm, DELTA_F, eps_t, delta, B_eff, 1)[0]
            all_rewards[seed, t] = compute_reward(
                noise_eval, C_est, eps_t, delta, alphas[t], arm, B_eff)
            all_selections[seed, t] = arm
    return all_rewards, all_selections


def run_measure_correct_lookup(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10,
                               B=None, bias=None, cal_rounds=100, n_cal_per_arm=20):
    """MeasureCorrectLookup：一次性"测量—修正"查表基线（v4，回应 A5）。

    部署校准阶段对每个合法机制各采样 n_cal_per_arm 次，估计实际噪声尺度倍数
    m_a = E|z_actual| / E|z_theory| 与实际通信比特（截断拉普拉斯）；随后按修正后的
    参数做理论期望 argmax（等价于用测量值修正的理论查表）。不进行逐轮在线学习。
    校准成本单独报告，不计入在线累计奖励。
    """
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    cal_costs = []
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        eps_cal = epsilons[0]
        # ---- 一次性校准：估计每个机制的实际噪声尺度倍数 ----
        m_scale = np.ones(K)
        for a in range(K):
            B_eff = max(compute_B_star(eps_cal), 0.1) if a == 4 else B
            z_act = np.array([sampler(a, DELTA_F, eps_cal, delta, B_eff, 1)[0]
                              for _ in range(n_cal_per_arm)])
            z_th = np.array([sample_noise(a, DELTA_F, eps_cal, delta, B_eff, size=1)[0]
                             for _ in range(n_cal_per_arm)])
            ratio = np.mean(np.abs(z_act)) / max(np.mean(np.abs(z_th)), 1e-9)
            m_scale[a] = ratio
        cal_costs.append(n_cal_per_arm * K)
        for t in range(n_rounds):
            eps_t = epsilons[t]
            alpha_t = alphas[t]
            C_est = scale_est.current()
            denom = max(abs(C_est) + 1.0, DELTA_F)
            mask = legal_arm_mask(eps_t, B)
            best_arm, best_val = 0, -np.inf
            for a in range(K):
                if not mask[a]:
                    continue
                B_eff = max(compute_B_star(eps_t), 0.1) if a == 4 else B
                denom_corr = denom / max(m_scale[a], 1e-9)
                r_util = theoretical_util_reward_v19(a, eps_t, denom_corr, delta, B_eff)
                comm_bits = get_comm_bits(eps_t, delta, B_eff, actual=True)
                r_comm = get_comm_reward(comm_bits)[a]
                val = alpha_t * r_util + (1 - alpha_t) * r_comm
                if val > best_val:
                    best_val, best_arm = val, a
            chosen_arm = best_arm
            B_chosen = max(compute_B_star(eps_t), 0.1) if chosen_arm == 4 else B
            noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B_chosen, 1)[0]
            scale_est.update(released_value(query_counts[t], chosen_arm, noise))
            noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B_chosen, 1)[0]
            all_rewards[seed, t] = compute_reward(
                noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B_chosen)
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections, float(np.mean(cal_costs))


def run_measure_correct_experiment():
    """测量—修正查表基线对比（v4，回应 A5）：正常标定 / Skellam λ 失准 / 通信误配。"""
    print("  测量—修正查表基线对比...")
    global SKELLAM_MULT, ACTUAL_TRLAP_COMM  # noqa
    headers = ['场景', '算法', '累计奖励均值', '标准差']
    rows = []

    def _row(scene, name, arr):
        return [scene, name, f'{arr.sum(axis=1).mean():.2f}', f'{arr.sum(axis=1).std():.2f}']

    # 场景 1：正常标定（C=100, ε=1.0）
    qc, eps, al = generate_stationary_scenario(N_ROUNDS, C_fixed=100)
    base = run_all_algorithms(qc, eps, al, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
    mc, _, cal_cost = run_measure_correct_lookup(qc, eps, al, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC)
    for n in ['MapLookup', 'Dynamic-TrLap', 'FixedSkellam', 'ETC', 'LinUCB', 'Continuous-Oracle']:
        rows.append(_row('正常标定', n, base[n]))
    rows.append(_row('正常标定', 'MeasureCorrectLookup', mc))

    # 场景 2：Skellam λ 失准（ε=0.1, C=1）
    qc2 = np.full(N_ROUNDS, 1)
    eps2 = np.full(N_ROUNDS, 0.1)
    al2 = np.full(N_ROUNDS, 0.8)
    SKELLAM_MULT = 10.0
    res2 = run_all_algorithms(qc2, eps2, al2, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
    mc2, _, _ = run_measure_correct_lookup(qc2, eps2, al2, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC)
    SKELLAM_MULT = 1.0
    for n in ['MapLookup', 'Dynamic-TrLap', 'FixedSkellam', 'ETC', 'LinUCB', 'Continuous-Oracle']:
        rows.append(_row('Skellam λ×10 失准', n, res2[n]))
    rows.append(_row('Skellam λ×10 失准', 'MeasureCorrectLookup', mc2))

    # 场景 3：截断拉普拉斯通信误配（ε=1.0, C=100）
    qc3, eps3, al3 = generate_stationary_scenario(N_ROUNDS, C_fixed=100)
    ACTUAL_TRLAP_COMM = 24
    res3 = run_all_algorithms(qc3, eps3, al3, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
    mc3, _, _ = run_measure_correct_lookup(qc3, eps3, al3, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC)
    ACTUAL_TRLAP_COMM = None
    for n in ['MapLookup', 'Dynamic-TrLap', 'FixedSkellam', 'ETC', 'LinUCB', 'Continuous-Oracle']:
        rows.append(_row('通信误配 24 比特', n, res3[n]))
    rows.append(_row('通信误配 24 比特', 'MeasureCorrectLookup', mc3))

    write_data_md(os.path.join(PHOTO_DIR, '28_measure_correct.md'),
                  '测量—修正查表基线对比（校准轮数 %d，每臂 %d 次）' % (N_ROUNDS, 20),
                  headers, rows)
    # 绘图：三场景 × 关键算法分组柱状图
    scenes = ['正常标定', 'Skellam λ×10 失准', '通信误配 24 比特']
    algos = ['MapLookup', 'FixedSkellam', 'ETC', 'LinUCB', 'MeasureCorrectLookup']
    vals = {sc: {a: 0.0 for a in algos} for sc in scenes}
    for r in rows:
        if r[0] in vals and r[1] in vals[r[0]]:
            vals[r[0]][r[1]] = float(r[2])
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(scenes))
    width = 0.16
    for i, a in enumerate(algos):
        ax.bar(x + (i - 2) * width, [vals[sc][a] for sc in scenes], width,
               label=a, edgecolor='black', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(scenes)
    ax.set_ylabel('累计奖励 (T=2000)')
    ax.set_title('一次性测量—修正查表 vs 学习类算法 vs 最优固定规则')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '28_measure_correct.png'), dpi=200)
    plt.close()
    print("    已保存 28_measure_correct.md / 28_measure_correct.png（校准样本量 %d/臂）" % 20)


def run_etc(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None, bias=None,
            m_explore=50):
    """ETC：探索-承诺基线。前 K×m 轮对每个合法臂轮询 m 次，
    此后承诺经验均值最高的合法臂并冻结（不再更新）。"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        arm_rewards = [[] for _ in range(K)]
        explore_budget = K * m_explore
        for t in range(n_rounds):
            eps_t = epsilons[t]
            C_est = scale_est.current()
            mask = legal_arm_mask(eps_t, B)
            if t < explore_budget:
                legal = np.where(mask)[0]
                if len(legal) == 0:
                    chosen_arm = 0
                else:
                    chosen_arm = int(legal[t % len(legal)])
                B_eff = max(compute_B_star(eps_t), 0.1) if chosen_arm == 4 else B
                noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B_eff, 1)[0]
                scale_est.update(released_value(query_counts[t], chosen_arm, noise))
                noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B_eff, 1)[0]
                reward = compute_reward(noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B_eff)
                arm_rewards[chosen_arm].append(reward)
                all_rewards[seed, t] = reward
                all_selections[seed, t] = chosen_arm
            else:
                means = np.array([np.mean(r) if len(r) > 0 else -np.inf for r in arm_rewards])
                legal_idx = np.where(mask)[0]
                if len(legal_idx) == 0:
                    chosen_arm, B_eff = 0, B
                else:
                    chosen_arm = int(legal_idx[np.argmax(means[legal_idx])])
                    B_eff = max(compute_B_star(eps_t), 0.1) if chosen_arm == 4 else B
                noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B_eff, 1)[0]
                scale_est.update(released_value(query_counts[t], chosen_arm, noise))
                noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B_eff, 1)[0]
                reward = compute_reward(noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B_eff)
                all_rewards[seed, t] = reward
                all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections


def run_ucb(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None, bias=None,
            c_ucb=1.0):
    """算法5: UCB - 经典UCB（非上下文，仅在合法机制中选取）；bonus = c_ucb·√(2ln t/n)"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        arm_rewards = [[] for _ in range(K)]
        arm_counts = np.zeros(K, dtype=int)
        for a in range(K):
            if not legal_arm_mask(epsilons[a], B)[a]:
                continue
            C_est = scale_est.current()
            noise = sampler(a, DELTA_F, epsilons[a], delta, B, 1)[0]
            scale_est.update(released_value(query_counts[a], a, noise))
            noise_eval = sampler(a, DELTA_F, epsilons[a], delta, B, 1)[0]
            reward = compute_reward(noise_eval, C_est, epsilons[a], delta, alphas[a], a, B)
            arm_rewards[a].append(reward)
            arm_counts[a] += 1
            all_rewards[seed, a] = reward
            all_selections[seed, a] = a
        for t in range(K, n_rounds):
            eps_t = epsilons[t]
            mask = legal_arm_mask(eps_t, B)
            ucb_values = np.full(K, -np.inf)
            for a in range(K):
                if not mask[a]:
                    continue
                mean_r = np.mean(arm_rewards[a])
                bonus = c_ucb * np.sqrt(2.0 * np.log(t + 1) / max(arm_counts[a], 1))
                ucb_values[a] = mean_r + bonus
            chosen_arm = int(np.argmax(ucb_values))
            C_est = scale_est.current()
            noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            scale_est.update(released_value(query_counts[t], chosen_arm, noise))
            noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            reward = compute_reward(noise_eval, C_est, eps_t, delta,
                                    alphas[t], chosen_arm, B)
            arm_rewards[chosen_arm].append(reward)
            arm_counts[chosen_arm] += 1
            all_rewards[seed, t] = reward
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections

def run_sw_linucb(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10,
                  alpha_param=1.0, B=None, sigma_est=1.0, window=SW_WINDOW, bias=None):
    """算法6: SW-LinUCB - 滑动窗口线性UCB（非平稳环境，无硬重置，隐私合规掩蔽）"""
    d = D_CONTEXT
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        normalizer = FeatureNormalizer(d)
        history_x = []
        history_r = []
        history_a = []
        A_inv = [np.eye(d) / (1.0 + RIDGE_LAMBDA) for _ in range(K)]
        b_vec = [np.zeros(d) for _ in range(K)]

        for t in range(n_rounds):
            q_t = query_counts[t]
            eps_t = epsilons[t]
            C_est = scale_est.current()
            x_raw = build_context(C_est, eps_t)
            x_t = normalizer.update_and_normalize(x_raw)

            mask = legal_arm_mask(eps_t, B)
            ucb_values = np.full(K, -np.inf)
            for a in range(K):
                if not mask[a]:
                    continue
                theta_hat = A_inv[a] @ b_vec[a]
                exploration = alpha_param * np.sqrt(x_t @ A_inv[a] @ x_t)
                ucb_values[a] = theta_hat @ x_t + exploration

            chosen_arm = int(np.argmax(ucb_values))
            noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            scale_est.update(released_value(q_t, chosen_arm, noise))
            noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            reward = compute_reward(noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B)

            history_x.append(x_t.copy())
            history_r.append(reward)
            history_a.append(chosen_arm)

            A_inv[chosen_arm] = woodbury_update(A_inv[chosen_arm], x_t)
            b_vec[chosen_arm] += reward * x_t

            if len(history_x) > window:
                x_old = history_x.pop(0)
                r_old = history_r.pop(0)
                a_old = history_a.pop(0)
                Ax = A_inv[a_old] @ x_old
                denom = 1.0 - x_old @ Ax
                if abs(denom) > 1e-12:
                    A_inv[a_old] = A_inv[a_old] + np.outer(Ax, Ax) / denom
                b_vec[a_old] -= r_old * x_old

            all_rewards[seed, t] = reward
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections

def run_linucb(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10,
               alpha_param=1.0, B=None, sigma_est=1.0, ridge_lambda=None, bias=None):
    """算法7: LinUCB - 8维特征线性UCB（Ridge正则化，无硬重置，隐私合规掩蔽）"""
    d = D_CONTEXT
    if ridge_lambda is None:
        ridge_lambda = RIDGE_LAMBDA
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        normalizer = FeatureNormalizer(d)
        A_inv = [np.eye(d) / (1.0 + ridge_lambda) for _ in range(K)]
        b_vec = [np.zeros(d) for _ in range(K)]
        for t in range(n_rounds):
            q_t = query_counts[t]
            eps_t = epsilons[t]
            C_est = scale_est.current()
            x_raw = build_context(C_est, eps_t)
            x_t = normalizer.update_and_normalize(x_raw)
            mask = legal_arm_mask(eps_t, B)
            ucb_values = np.full(K, -np.inf)
            for a in range(K):
                if not mask[a]:
                    continue
                theta_hat = A_inv[a] @ b_vec[a]
                exploration = alpha_param * np.sqrt(x_t @ A_inv[a] @ x_t)
                ucb_values[a] = theta_hat @ x_t + exploration
            chosen_arm = int(np.argmax(ucb_values))
            noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            scale_est.update(released_value(q_t, chosen_arm, noise))
            noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            reward = compute_reward(noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B)
            A_inv[chosen_arm] = woodbury_update(A_inv[chosen_arm], x_t)
            b_vec[chosen_arm] += reward * x_t
            all_rewards[seed, t] = reward
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections

def run_lints(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10,
              v=1.0, B=None, sigma_est=1.0, bias=None):
    """算法8: LinTS - 线性Thompson Sampling（Ridge正则化，无硬重置，隐私合规掩蔽）"""
    d = D_CONTEXT
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        normalizer = FeatureNormalizer(d)
        B_inv = [np.eye(d) / (1.0 + RIDGE_LAMBDA) for _ in range(K)]
        mu_hat = [np.zeros(d) for _ in range(K)]
        f_vec = [np.zeros(d) for _ in range(K)]
        for t in range(n_rounds):
            q_t = query_counts[t]
            eps_t = epsilons[t]
            C_est = scale_est.current()
            x_raw = build_context(C_est, eps_t)
            x_t = normalizer.update_and_normalize(x_raw)
            mask = legal_arm_mask(eps_t, B)
            sampled_values = np.full(K, -np.inf)
            for a in range(K):
                if not mask[a]:
                    continue
                cov = v ** 2 * B_inv[a]
                cov = (cov + cov.T) / 2
                L = np.linalg.cholesky(cov + 1e-10 * np.eye(d))
                mu_tilde = mu_hat[a] + L @ np.random.standard_normal(d)
                sampled_values[a] = mu_tilde @ x_t
            chosen_arm = int(np.argmax(sampled_values))
            noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            scale_est.update(released_value(q_t, chosen_arm, noise))
            noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            reward = compute_reward(noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B)
            B_inv[chosen_arm] = woodbury_update(B_inv[chosen_arm], x_t)
            f_vec[chosen_arm] += reward * x_t
            mu_hat[chosen_arm] = B_inv[chosen_arm] @ f_vec[chosen_arm]
            all_rewards[seed, t] = reward
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections

def run_dp_bayes_ts(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10,
                    v=1.0, B=None, sigma_est=1.0,
                    n_virtual=N_VIRTUAL, prior_strength=PRIOR_STRENGTH, bias=None):
    """
    算法9: DP-BayesTS - 利用DP理论先验的贝叶斯Thompson Sampling（无硬重置，隐私合规掩蔽）
    """
    d = D_CONTEXT
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)

    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        normalizer = FeatureNormalizer(d)
        ridge_prec = (1.0 / THETA_PRIOR_VAR + RIDGE_LAMBDA)
        Sigma = [np.eye(d) / ridge_prec for _ in range(K)]
        Sigma_inv = [np.eye(d) * ridge_prec for _ in range(K)]
        mu = [np.zeros(d) for _ in range(K)]

        virtual_eps = np.linspace(0.15, 2.5, n_virtual)
        virtual_C = np.random.lognormal(mean=5, sigma=2.0, size=n_virtual)
        virtual_C = np.clip(virtual_C, 1, 50000)

        # v3（A6）：先验与在线更新统一到同一 Welford 标准化框架——
        # 以虚拟上下文的统计初始化 normalizer，先验特征经同一变换标准化，
        # 消除"先验用原始特征、在线用归一化特征"的尺度失配。
        virtual_x = np.array([build_context(vc, ve) for vc, ve in zip(virtual_C, virtual_eps)])
        normalizer.n = len(virtual_x)
        normalizer.mean = virtual_x.mean(axis=0).copy()
        normalizer.M2 = ((virtual_x - normalizer.mean) ** 2).sum(axis=0)
        if normalizer.n > 1:
            normalizer.std = np.sqrt(np.maximum(normalizer.M2 / (normalizer.n - 1), 1e-10))

        def _norm_prior(x):
            xn = (x - normalizer.mean) / (normalizer.std + 1e-8)
            xn[0] = 1.0
            return xn

        for a in range(K):
            prior_prec = Sigma_inv[a].copy()
            prior_info = prior_prec @ mu[a]
            for vc, ve in zip(virtual_C, virtual_eps):
                x_v = _norm_prior(build_context(vc, ve))
                denom_v = max(vc + 1, DELTA_F)
                r_v = theoretical_reward_v19(a, ve, 0.8, denom_v, delta, B)
                r_v = max(0.01, min(0.99, r_v))
                w = prior_strength / n_virtual
                prior_prec += w * np.outer(x_v, x_v) / NOISE_VAR
                prior_info += w * r_v * x_v / NOISE_VAR
            Sigma_inv[a] = prior_prec
            Sigma[a] = np.linalg.inv(prior_prec + 1e-10 * np.eye(d))
            mu[a] = Sigma[a] @ prior_info

        for t in range(n_rounds):
            q_t = query_counts[t]
            eps_t = epsilons[t]
            C_est = scale_est.current()
            x_raw = build_context(C_est, eps_t)
            x_t = normalizer.update_and_normalize(x_raw)
            mask = legal_arm_mask(eps_t, B)
            sampled_values = np.full(K, -np.inf)
            for a in range(K):
                if not mask[a]:
                    continue
                cov = v ** 2 * Sigma[a]
                cov = (cov + cov.T) / 2
                try:
                    L = np.linalg.cholesky(cov + 1e-10 * np.eye(d))
                    mu_tilde = mu[a] + L @ np.random.standard_normal(d)
                except np.linalg.LinAlgError:
                    mu_tilde = mu[a]
                sampled_values[a] = mu_tilde @ x_t
            chosen_arm = int(np.argmax(sampled_values))
            noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            scale_est.update(released_value(q_t, chosen_arm, noise))
            noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            reward = compute_reward(noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B)
            Sigma_inv[chosen_arm] += np.outer(x_t, x_t) / NOISE_VAR
            Sx = Sigma[chosen_arm] @ x_t
            Sigma[chosen_arm] -= np.outer(Sx, Sx) / (x_t @ Sx + NOISE_VAR)
            residual = reward - x_t @ mu[chosen_arm]
            Snew_x = Sigma[chosen_arm] @ x_t
            mu[chosen_arm] += Snew_x * residual / NOISE_VAR
            all_rewards[seed, t] = reward
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections

def run_continuous_oracle(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None, bias=None):
    """
    算法10: Continuous-Oracle - 联合搜索（机制, B）。
    B 采用精确最优解 B=B_min：截断拉普拉斯的期望效用随 B 递减（截断越紧噪声越小）、
    通信比特数随 B 非减，故复合奖励在最小合法截断参数 B_min 处取最大值，无需数值优化。
    期望奖励口径与实际奖励一致（denom=max(|q|+1,Delta_f)）。
    """
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = epsilons[t]
            alpha_t = alphas[t]
            q_t = query_counts[t]
            C_est = scale_est.current()
            denom = max(abs(C_est) + 1, DELTA_F)
            B_min = compute_B_star(eps_t)

            best_reward_exp = -np.inf
            best_arm = 0
            best_B = B_TRUNC

            for a in range(K):
                if a == 4:  # TrLap: B = B_min（精确最优）
                    B_opt = max(B_min, 0.1)
                    r_exp = theoretical_reward_v19(a, eps_t, alpha_t, denom, delta, B_opt)
                    if r_exp > best_reward_exp:
                        best_reward_exp = r_exp
                        best_arm = a
                        best_B = B_opt
                else:
                    r_exp = theoretical_reward_v19(a, eps_t, alpha_t, denom, delta, B_TRUNC)
                    if r_exp > best_reward_exp:
                        best_reward_exp = r_exp
                        best_arm = a
                        best_B = B_TRUNC

            noise = sampler(best_arm, DELTA_F, eps_t, delta, best_B, 1)[0]
            scale_est.update(released_value(q_t, best_arm, noise))
            noise_eval = sampler(best_arm, DELTA_F, eps_t, delta, best_B, 1)[0]
            reward = compute_reward(noise_eval, C_est, eps_t, delta, alpha_t, best_arm, best_B)
            all_rewards[seed, t] = reward
            all_selections[seed, t] = best_arm
    return all_rewards, all_selections

def run_theoretical_oracle(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10, B=None, bias=None):
    """
    算法11: Theoretical-Oracle - 固定 B 下按理论期望（实际奖励口径）选择最优机制。
    """
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    sampler = _make_sampler(bias)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = epsilons[t]
            alpha_t = alphas[t]
            q_t = query_counts[t]
            C_est = scale_est.current()
            denom = max(abs(C_est) + 1, DELTA_F)
            expected_rewards = np.zeros(K)
            for a in range(K):
                expected_rewards[a] = theoretical_reward_v19(a, eps_t, alpha_t, denom, delta, B)
            chosen_arm = int(np.argmax(expected_rewards))
            noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            scale_est.update(released_value(q_t, chosen_arm, noise))
            noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B, 1)[0]
            reward = compute_reward(noise_eval, C_est, eps_t, delta, alpha_t, chosen_arm, B)
            all_rewards[seed, t] = reward
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections


def debug_oracle_detailed(query_counts, epsilons, alphas, delta, n_rounds, B=None, label=""):
    """调试函数：打印Oracle每轮选择的臂和各臂理论期望奖励（实际奖励口径）"""
    print(f"\n  [DEBUG Oracle] {label}")
    print(f"  {'轮次':>5s} | {'ε':>6s} | {'α':>4s} | {'选择臂':>6s} | ", end="")
    for a in range(K):
        print(f"{'臂'+str(a):>8s}", end=" | ")
    print(f"{'实际奖励':>8s}")
    arm_counts = np.zeros(K, dtype=int)
    for t in range(min(30, n_rounds)):
        eps_t = epsilons[t]
        alpha_t = alphas[t]
        q_t = query_counts[t]
        C_est = scale_est.current()
        denom = max(abs(C_est) + 1, DELTA_F)
        expected_rewards = np.zeros(K)
        for a in range(K):
            expected_rewards[a] = theoretical_reward_v19(a, eps_t, alpha_t, denom, delta, B)
        chosen_arm = int(np.argmax(expected_rewards))
        noise = sample_noise(chosen_arm, DELTA_F, eps_t, delta, B, size=1)[0]
        scale_est.update(released_value(q_t, chosen_arm, noise))
        noise_eval = sample_noise(chosen_arm, DELTA_F, eps_t, delta, B, size=1)[0]
        reward = compute_reward(noise_eval, C_est, eps_t, delta, alpha_t, chosen_arm, B)
        arm_counts[chosen_arm] += 1
        print(f"  {t:5d} | {eps_t:6.3f} | {alpha_t:4.2f} | {chosen_arm:6d} | ", end="")
        for a in range(K):
            print(f"{expected_rewards[a]:8.4f}", end=" | ")
        print(f"{reward:8.4f}")
    arm_counts_full = np.zeros(K, dtype=int)
    for t in range(n_rounds):
        eps_t = epsilons[t]
        alpha_t = alphas[t]
        q_t = query_counts[t]
        C_est = scale_est.current()
        denom = max(abs(C_est) + 1, DELTA_F)
        expected_rewards = np.array([theoretical_reward_v19(a, eps_t, alpha_t, denom, delta, B) for a in range(K)])
        chosen_arm = int(np.argmax(expected_rewards))
        noise = sample_noise(chosen_arm, DELTA_F, eps_t, delta, B, size=1)[0]
        scale_est.update(released_value(q_t, chosen_arm, noise))
        noise_eval = sample_noise(chosen_arm, DELTA_F, eps_t, delta, B, size=1)[0]
        reward = compute_reward(noise_eval, C_est, eps_t, delta, alpha_t, chosen_arm, B)
        arm_counts_full[chosen_arm] += 1
    for a in range(K):
        print(f"    臂{a} ({MECHANISM_NAMES[a]}): 选择{arm_counts_full[a]}次 ({100*arm_counts_full[a]/n_rounds:.1f}%)")
    print()

# ============================================================
# 场景生成器
# ============================================================

def generate_stationary_scenario(n_rounds, C_fixed=100, eps_fixed=1.0, alpha_fixed=0.8):
    query_counts = np.full(n_rounds, C_fixed)
    epsilons = np.full(n_rounds, eps_fixed)
    alphas = np.full(n_rounds, alpha_fixed)
    return query_counts, epsilons, alphas


def generate_mean_query_scenario(n_rounds, eps_fixed=1.0, alpha_fixed=0.8, seed=0):
    np.random.seed(seed)
    query_counts = np.random.normal(0, 10, n_rounds)
    epsilons = np.full(n_rounds, eps_fixed)
    alphas = np.full(n_rounds, alpha_fixed)
    return query_counts, epsilons, alphas


def generate_nonstationary_eps_scenario(n_rounds, C_fixed=100, alpha_fixed=0.8):
    query_counts = np.full(n_rounds, C_fixed)
    epsilons = np.ones(n_rounds)
    epsilons[1000:] = 0.1
    alphas = np.full(n_rounds, alpha_fixed)
    return query_counts, epsilons, alphas


def generate_dynamic_alpha_scenario(n_rounds, C_fixed=100):
    query_counts = np.full(n_rounds, C_fixed)
    epsilons = np.ones(n_rounds)
    epsilons[1000:] = 0.01
    alphas = np.full(n_rounds, 0.8)
    alphas[1000:] = 0.2
    return query_counts, epsilons, alphas


def generate_alpha_half_scenario(n_rounds, C_fixed=100, eps_fixed=1.0):
    query_counts = np.full(n_rounds, C_fixed)
    epsilons = np.full(n_rounds, eps_fixed)
    alphas = np.full(n_rounds, 0.5)
    return query_counts, epsilons, alphas


def generate_composite_nonstationary_scenario(n_rounds, csv_path, seed=0):
    np.random.seed(seed)
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    data = df['age'].values

    query_counts = np.zeros(n_rounds)
    epsilons = np.zeros(n_rounds)
    alphas = np.full(n_rounds, 0.8)

    thresholds_p1 = np.random.uniform(50, 70, 1000)
    query_counts[:1000] = np.array([np.sum(data > x) for x in thresholds_p1])
    epsilons[:1000] = 1.0

    thresholds_p2 = np.random.uniform(20, 40, 1000)
    query_counts[1000:] = np.array([np.sum(data > x) for x in thresholds_p2])
    epsilons[1000:] = 0.3

    return query_counts, epsilons, alphas


def generate_real_count_queries(csv_path, column, n, eps_fixed, seed=0, alpha_fixed=0.8):
    np.random.seed(seed)
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    data = df[column].values.astype(float)
    if len(data) == 0:
        raise ValueError(f"无法从 {csv_path} 加载数据, column={column}")
    col_min = np.min(data)
    col_max = np.max(data)
    thresholds = np.random.uniform(col_min + 0.1 * (col_max - col_min),
                                   col_max - 0.1 * (col_max - col_min), n)
    query_counts = np.array([np.sum(data > x) for x in thresholds])
    epsilons = np.full(n, eps_fixed)
    alphas = np.full(n, alpha_fixed)
    return query_counts, epsilons, alphas


def make_real_scale_factory(csv_path, column, n, seed=42, eps0=1.0):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    data = df[column].values.astype(float)
    rng = np.random.RandomState(seed)
    col_min, col_max = float(np.min(data)), float(np.max(data))
    thresholds = rng.uniform(col_min + 0.1 * (col_max - col_min),
                             col_max - 0.1 * (col_max - col_min), n)
    return lambda estimator_seed: DPHistScaleEstimator(
        data, thresholds, eps0=eps0, seed=estimator_seed, n_bins=64)


def generate_mispecified_scenario(n_rounds, C_fixed=100, eps_fixed=1.0, alpha_fixed=0.8):
    """模型误设场景：恒定参数"""
    query_counts = np.full(n_rounds, C_fixed)
    epsilons = np.full(n_rounds, eps_fixed)
    alphas = np.full(n_rounds, alpha_fixed)
    return query_counts, epsilons, alphas


def generate_mispecified_nonstationary_scenario(n_rounds, C_fixed=100, alpha_fixed=0.8):
    """模型误设非平稳场景"""
    query_counts = np.full(n_rounds, C_fixed)
    epsilons = np.ones(n_rounds)
    epsilons[1000:] = 0.1
    alphas = np.full(n_rounds, alpha_fixed)
    return query_counts, epsilons, alphas


# ============================================================
# 模型误设场景的完整运行函数
# ============================================================

def run_all_algorithms_biased(qc, eps, alphas_arr, delta, n_rounds, n_seeds, B, sigma_est=1.0,
                               bias=1.2, scale_factory=None):
    """运行全部15种算法（模型误设版本；带结果缓存）"""
    tag = 'real' if scale_factory is not None else 'syn'
    key = ('biased', _scenario_sig(qc, eps, alphas_arr, delta, n_rounds, n_seeds,
                                   B, bias, tag, sigma_est))
    if key in _RESULTS_CACHE:
        return _RESULTS_CACHE[key]
    res = _run_all_algorithms_biased_impl(qc, eps, alphas_arr, delta, n_rounds, n_seeds,
                                          B, sigma_est=sigma_est, bias=bias,
                                          scale_factory=scale_factory)
    _RESULTS_CACHE[key] = res
    return res


def _run_all_algorithms_biased_impl(qc, eps, alphas_arr, delta, n_rounds, n_seeds, B, sigma_est=1.0,
                                    bias=1.2, scale_factory=None):
    """运行全部15种算法（模型误设版本：噪声有偏，Oracle理论无偏，均带隐私合规掩蔽）"""
    global _ACTIVE_SCALE_FACTORY
    _ACTIVE_SCALE_FACTORY = scale_factory
    results = {}
    rew, sel = run_random(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B, bias=bias)
    results['Random'] = rew
    results['Random_sel'] = sel

    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = eps[t]
            C_est = scale_est.current()
            noise = sample_noise_biased(0, DELTA_F, eps_t, delta, B, size=1, bias=bias)[0]
            scale_est.update(released_value(qc[t], 0, noise))
            noise_eval = sample_noise_biased(0, DELTA_F, eps_t, delta, B, size=1, bias=bias)[0]
            all_rewards[seed, t] = compute_reward(noise_eval, C_est, eps_t, delta, alphas_arr[t], 0, B)
            all_selections[seed, t] = 0
    results['FixedLap'] = all_rewards
    results['FixedLap_sel'] = all_selections

    B_local = B_TRUNC if B is None else B
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = eps[t]
            C_est = scale_est.current()
            if is_trlap_legal(eps_t, B_local):
                noise = sample_noise_biased(4, DELTA_F, eps_t, delta, B_local, size=1, bias=bias)[0]
                scale_est.update(released_value(qc[t], 4, noise))
                noise_eval = sample_noise_biased(4, DELTA_F, eps_t, delta, B_local, size=1, bias=bias)[0]
                all_rewards[seed, t] = compute_reward(noise_eval, C_est, eps_t, delta, alphas_arr[t], 4, B_local)
                all_selections[seed, t] = 4
            else:
                noise = sample_noise_biased(0, DELTA_F, eps_t, delta, B_local, size=1, bias=bias)[0]
                scale_est.update(released_value(qc[t], 0, noise))
                noise_eval = sample_noise_biased(0, DELTA_F, eps_t, delta, B_local, size=1, bias=bias)[0]
                all_rewards[seed, t] = compute_reward(noise_eval, C_est, eps_t, delta, alphas_arr[t], 0, B_local)
                all_selections[seed, t] = 0
    results['FixedTrLap'] = all_rewards
    results['FixedTrLap_sel'] = all_selections

    rew, sel = run_fixed_gauss(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B, bias=bias)
    results['FixedGauss'] = rew
    results['FixedGauss_sel'] = sel

    rew, sel = run_fixed_skellam(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B, bias=bias)
    results['FixedSkellam'] = rew
    results['FixedSkellam_sel'] = sel

    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        for t in range(n_rounds):
            eps_t = eps[t]
            B_min = compute_B_star(eps_t)
            B_adapt = max(B_TRUNC, B_min)
            C_est = scale_est.current()
            noise = sample_noise_biased(4, DELTA_F, eps_t, delta, B_adapt, size=1, bias=bias)[0]
            scale_est.update(released_value(qc[t], 4, noise))
            noise_eval = sample_noise_biased(4, DELTA_F, eps_t, delta, B_adapt, size=1, bias=bias)[0]
            all_rewards[seed, t] = compute_reward(noise_eval, C_est, eps_t, delta, alphas_arr[t], 4, B_adapt)
            all_selections[seed, t] = 4
    results['Dynamic-TrLap'] = all_rewards
    results['Dynamic-TrLap_sel'] = all_selections

    rew, sel = run_map_lookup(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B, bias=bias)
    results['MapLookup'] = rew
    results['MapLookup_sel'] = sel

    rew, sel = run_etc(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B, bias=bias)
    results['ETC'] = rew
    results['ETC_sel'] = sel

    rew, sel = run_ucb(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B, bias=bias)
    results['UCB'] = rew
    results['UCB_sel'] = sel
    rew, sel = run_sw_linucb(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds,
                             alpha_param=ALPHA_PARAM_LIN, B=B, sigma_est=sigma_est, bias=bias)
    results['SW-LinUCB'] = rew
    results['SW-LinUCB_sel'] = sel
    rew, sel = run_linucb(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds,
                          alpha_param=ALPHA_PARAM_LIN, B=B, sigma_est=sigma_est, bias=bias)
    results['LinUCB'] = rew
    results['LinUCB_sel'] = sel
    rew, sel = run_lints(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds,
                         B=B, sigma_est=sigma_est, bias=bias)
    results['LinTS'] = rew
    results['LinTS_sel'] = sel
    rew, sel = run_dp_bayes_ts(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds,
                                B=B, sigma_est=sigma_est, bias=bias)
    results['DP-BayesTS'] = rew
    results['DP-BayesTS_sel'] = sel
    rew, sel = run_continuous_oracle(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B, bias=bias)
    results['Continuous-Oracle'] = rew
    results['Continuous-Oracle_sel'] = sel
    rew, sel = run_theoretical_oracle(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B, bias=bias)
    results['Theoretical-Oracle'] = rew
    results['Theoretical-Oracle_sel'] = sel
    return results


# ============================================================
# 统一运行框架（正常场景）
# ============================================================

def _scenario_sig(qc, eps, alphas_arr, delta, n_rounds, n_seeds, B, bias, scale_tag,
                  sigma_est=1.0):
    """场景签名（用于结果缓存，避免跨绘图函数重复计算同一场景）。"""
    import hashlib
    h = hashlib.md5()
    for arr in (qc, eps, alphas_arr):
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
        h.update(a.tobytes())
    h.update(f'|{delta}|{n_rounds}|{n_seeds}|{B}|{bias}|{scale_tag}'
             f'|{SKELLAM_MULT}|{ACTUAL_TRLAP_COMM}'
             f'|sigma_est={sigma_est}|variant={VARIANT}'.encode())
    return h.hexdigest()


_RESULTS_CACHE = {}


def run_all_algorithms(qc, eps, alphas_arr, delta, n_rounds, n_seeds, B, sigma_est=1.0,
                       scale_factory=None):
    """运行全部15种算法（带结果缓存；scale_factory：真实数据场景的规模估计器工厂）"""
    tag = 'real' if scale_factory is not None else 'syn'
    key = ('plain', _scenario_sig(qc, eps, alphas_arr, delta, n_rounds, n_seeds,
                                  B, None, tag, sigma_est))
    if key in _RESULTS_CACHE:
        return _RESULTS_CACHE[key]
    res = _run_all_algorithms_impl(qc, eps, alphas_arr, delta, n_rounds, n_seeds, B,
                                   sigma_est=sigma_est, scale_factory=scale_factory)
    _RESULTS_CACHE[key] = res
    return res


def _run_all_algorithms_impl(qc, eps, alphas_arr, delta, n_rounds, n_seeds, B, sigma_est=1.0,
                             scale_factory=None):
    """运行全部15种算法（scale_factory：真实数据场景传入 DPHistScaleEstimator 工厂）"""
    global _ACTIVE_SCALE_FACTORY
    _ACTIVE_SCALE_FACTORY = scale_factory
    results = {}

    rew, sel = run_random(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['Random'] = rew
    results['Random_sel'] = sel

    rew, sel = run_fixed_laplace(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['FixedLap'] = rew
    results['FixedLap_sel'] = sel

    rew, sel = run_fixed_trlap(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['FixedTrLap'] = rew
    results['FixedTrLap_sel'] = sel

    rew, sel = run_fixed_gauss(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['FixedGauss'] = rew
    results['FixedGauss_sel'] = sel

    rew, sel = run_fixed_skellam(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['FixedSkellam'] = rew
    results['FixedSkellam_sel'] = sel

    rew, sel = run_dynamic_trlap(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['Dynamic-TrLap'] = rew
    results['Dynamic-TrLap_sel'] = sel

    rew, sel = run_map_lookup(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['MapLookup'] = rew
    results['MapLookup_sel'] = sel

    rew, sel = run_etc(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['ETC'] = rew
    results['ETC_sel'] = sel

    rew, sel = run_ucb(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['UCB'] = rew
    results['UCB_sel'] = sel

    rew, sel = run_sw_linucb(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds,
                              alpha_param=ALPHA_PARAM_LIN, B=B, sigma_est=sigma_est)
    results['SW-LinUCB'] = rew
    results['SW-LinUCB_sel'] = sel

    rew, sel = run_linucb(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds,
                          alpha_param=ALPHA_PARAM_LIN, B=B, sigma_est=sigma_est)
    results['LinUCB'] = rew
    results['LinUCB_sel'] = sel

    rew, sel = run_lints(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds,
                         B=B, sigma_est=sigma_est)
    results['LinTS'] = rew
    results['LinTS_sel'] = sel

    rew, sel = run_dp_bayes_ts(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds,
                                B=B, sigma_est=sigma_est,
                                n_virtual=N_VIRTUAL, prior_strength=PRIOR_STRENGTH)
    results['DP-BayesTS'] = rew
    results['DP-BayesTS_sel'] = sel

    rew, sel = run_continuous_oracle(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['Continuous-Oracle'] = rew
    results['Continuous-Oracle_sel'] = sel

    rew, sel = run_theoretical_oracle(qc, eps, alphas_arr, delta, n_rounds, n_seeds=n_seeds, B=B)
    results['Theoretical-Oracle'] = rew
    results['Theoretical-Oracle_sel'] = sel

    return results


# ============================================================
# 绘图辅助函数
# ============================================================

def write_data_md(filepath, title, headers, data_rows):
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"# {title}\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in data_rows:
            f.write("| " + " | ".join(str(x) for x in row) + " |\n")


def sci_notation_latex(val):
    if val == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(val))))
    coeff = val / (10 ** exp)
    if abs(coeff - 1.0) < 0.01:
        return f"$10^{{{exp}}}$"
    else:
        return f"${coeff:.1f} \\times 10^{{{exp}}}$"


def smooth_curve(data, window=100):
    return np.convolve(data, np.ones(window) / window, mode='valid')


def print_scenario_results(results, title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    for label in ALGO_LABELS:
        total_mean = results[label].sum(axis=1).mean()
        total_std = results[label].sum(axis=1).std()
        print(f"  {label:20s}: {total_mean:10.2f} +/- {total_std:.2f}")
    print()


def paired_ttest_results(results):
    random_cum = results['Random'].sum(axis=1)
    print("  Paired t-test (vs Random):")
    for label in ALGO_LABELS[1:-1]:  # 跳过Random和Theoretical-Oracle
        algo_cum = results[label].sum(axis=1)
        t_stat, p_val = stats.ttest_rel(algo_cum, random_cum)
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."
        print(f"    {label:20s}: t={t_stat:7.3f}, p={p_val:.2e} {sig}")
    # Oracle vs Random
    oracle_cum = results['Theoretical-Oracle'].sum(axis=1)
    t_stat, p_val = stats.ttest_rel(oracle_cum, random_cum)
    sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."
    print(f"    {'Theoretical-Oracle':20s}: t={t_stat:7.3f}, p={p_val:.2e} {sig}")
    print()


def _panel(ax, letter, text):
    """统一子图标签：(a) 累积奖励。场景名由正文题注承担，不再重复进图内。"""
    if _PS_AVAILABLE:
        _PS.panel_label(ax, letter, text)
    else:
        ax.set_title(f'({letter}) {text}')


def plot_four_panel(results, title_prefix, filename, show_phase_line=False,
                    phase_point=1000, phase_label="", show_mechanism_sel='LinUCB'):
    """通用四面板图（v8：统一出版级样式，15 条算法改为共用底部图例去遮挡）"""
    colors_map = dict(zip(ALGO_LABELS, ALGO_COLORS))
    hl = ['LinUCB', 'DP-BayesTS', 'Theoretical-Oracle', 'SW-LinUCB']
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    def _style_curve(ax, name):
        lw = 2.0 if name in hl else 1.1
        ls = '--' if name == 'Theoretical-Oracle' else '-'
        return lw, ls

    # 左上：累计奖励
    ax = axes[0, 0]
    for name in ALGO_LABELS:
        lw, ls = _style_curve(ax, name)
        ax.plot(np.cumsum(results[name].mean(axis=0)), label=name,
                color=colors_map[name], linewidth=lw, linestyle=ls)
    if show_phase_line:
        ax.axvline(x=phase_point, color='#B5443C', linestyle=':', alpha=0.9, linewidth=1.6)
        # [v10] 标注上移到大片空白带（曲线在 t=phase_point 处只到轴高约一半），
        #       并加白色底衬，彻底避免红字压在曲线上
        ax.text(phase_point, ax.get_ylim()[1] * 0.90, phase_label, ha='center', va='top',
                fontsize=12.5, color='#B5443C',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='white',
                          edgecolor='none', alpha=0.80))
    ax.set_xlabel('轮次 $t$')
    ax.set_ylabel('累积奖励')
    _panel(ax, 'a', '累积奖励')
    ax.grid(alpha=0.85)

    # 右上：滑动窗口平均奖励
    ax = axes[0, 1]
    window = 100
    for name in ALGO_LABELS:
        lw, ls = _style_curve(ax, name)
        ax.plot(smooth_curve(results[name].mean(axis=0), window), label=name,
                color=colors_map[name], linewidth=lw, linestyle=ls)
    if show_phase_line and phase_point - window // 2 < N_ROUNDS - window:
        ax.axvline(x=phase_point - window // 2, color='red', linestyle=':',
                   alpha=0.8, linewidth=1.6)
    ax.set_xlabel('轮次 $t$')
    ax.set_ylabel(f'滑动平均奖励（窗口={window}）')
    _panel(ax, 'b', '滑动窗口奖励')
    ax.grid(alpha=0.85)

    # 左下：臂选择频率（指定算法）
    ax = axes[1, 0]
    sel_data = results.get(f'{show_mechanism_sel}_sel', results['LinUCB_sel'])
    window_sel = 200
    for mech_idx in range(K):
        sel_freq = np.array([np.mean(sel_data[:, max(0, t - window_sel):t + 1] == mech_idx)
                             for t in range(N_ROUNDS)])
        ax.plot(sel_freq, label=MECHANISM_NAMES[mech_idx],
                color=MECHANISM_COLORS[mech_idx], linewidth=1.4)
    if show_phase_line:
        ax.axvline(x=phase_point, color='red', linestyle=':', alpha=0.8, linewidth=1.6)
    ax.set_xlabel('轮次 $t$')
    ax.set_ylabel('机制选择频率')
    _panel(ax, 'c', f'{show_mechanism_sel} 机制选择频率')
    ax.grid(alpha=0.85)
    ax.set_ylim([0, 1])
    # [v10] 机制图例不再置于轴内：机制选择频率曲线会升至 1.0（截断拉普拉斯），
    #       轴内任何位置都会与其交叠；改由整图底部第二行图例统一承担（见函数末尾）

    # 右下：最终累计奖励柱状图
    ax = axes[1, 1]
    final_means = [results[name].sum(axis=1).mean() for name in ALGO_LABELS]
    final_stds = [results[name].sum(axis=1).std() for name in ALGO_LABELS]
    ax.bar(ALGO_LABELS, final_means, color=ALGO_COLORS,
           edgecolor='white', linewidth=0.6, yerr=final_stds,
           capsize=3, error_kw={'linewidth': 0.9})
    ax.set_ylabel('最终累计奖励')
    _panel(ax, 'd', '最终累计奖励')
    ax.grid(axis='y', alpha=0.85)
    plt.setp(ax.get_xticklabels(), rotation=40, ha='right', fontsize=12)

    # [v10] 图例全部移出绘图区：上排 = 15 条算法，下排 = 5 种机制。
    #       原方案（算法图例置底 + 机制图例置 (c) 轴内）中，机制图例必然与
    #       截断拉普拉斯选择频率曲线交叠，现统一外置根治。
    algo_h, algo_l = axes[0, 0].get_legend_handles_labels()
    mech_h, mech_l = axes[1, 0].get_legend_handles_labels()
    if _PS_AVAILABLE:
        _mk = _PS.legend_below_fig
    else:
        def _mk(f, h, l, ncol, dy):
            return f.legend(h, l, loc='lower center', ncol=ncol,
                            frameon=False, bbox_to_anchor=(0.5, dy))
    _mk(fig, algo_h, algo_l, ncol=5, dy=0.045)
    _mk(fig, mech_h, mech_l, ncol=5, dy=0.006)
    fig.tight_layout(rect=(0, 0.125, 1, 1))
    plt.savefig(os.path.join(PHOTO_DIR, filename))
    plt.close()


# ============================================================
# 图表1：方差对比
# ============================================================

def plot_variance_comparison():
    epsilons = np.linspace(0.1, 3.0, 50)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    ax = axes[0]
    for i, name in enumerate(MECHANISM_NAMES):
        if name == '拉普拉斯':
            vars_vals = [var_laplace(DELTA_F, eps) for eps in epsilons]
        elif name == '高斯':
            vars_vals = [var_gaussian(DELTA_F, eps, DELTA) for eps in epsilons]
        elif name == '离散高斯':
            vars_vals = [var_discrete_gaussian(DELTA_F, eps, DELTA) for eps in epsilons]
        elif name == 'Skellam':
            vars_vals = [var_skellam(DELTA_F, eps) for eps in epsilons]
        else:
            vars_vals = [var_truncated_laplace(DELTA_F, eps, B_TRUNC) for eps in epsilons]
        ax.plot(epsilons, vars_vals, label=name, linewidth=2, color=MECHANISM_COLORS[i])
    ax.set_xlabel('隐私预算 ε')
    ax.set_ylabel('方差 (Var)')
    delta_label = sci_notation_latex(DELTA)
    ax.set_title(f'五种DP机制方差'
                 f'($\\delta$={delta_label}, B={B_TRUNC})')
    _loc = _PS.pick_legend_loc(ax) if _PS_AVAILABLE else 'best'
    ax.legend(loc=_loc, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
    ax.grid(alpha=0.3)
    ax.set_yscale('log')
    ax.set_xlim([0.1, 3.0])

    # Skellam 方差在 (ε,δ) 口径下不占优（见 02_skellam_comparison）
    ax.annotate('Skellam $2\\lambda^\\star$ 在同一 $(\\varepsilon,\\delta)$ 下\n'
                '大于拉普拉斯/高斯',
                xy=(1.0, var_skellam(DELTA_F, 1.0)),
                xytext=(1.35, var_skellam(DELTA_F, 1.0) * 4.2),
                fontsize=12, color='#B5443C',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor='none', alpha=0.80),
                arrowprops=dict(arrowstyle='->', color='#B5443C', lw=1.5))

    ax = axes[1]
    for i in range(K):
        util_rewards = [theoretical_util_reward_v19(i, eps, 2.0, DELTA, B_TRUNC) for eps in epsilons]
        ax.plot(epsilons, util_rewards, label=MECHANISM_NAMES[i], linewidth=2,
                color=MECHANISM_COLORS[i])
    ax.set_xlabel('隐私预算 ε')
    ax.set_ylabel(r'期望效用奖励 $E[r_{\mathrm{util}}]$')
    ax.set_title(f' Oracle理论期望效用（$\\delta$={delta_label}, 小查询，归一化基准 s=2）')
    _loc = _PS.pick_legend_loc(ax) if _PS_AVAILABLE else 'best'
    ax.legend(loc=_loc, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
    ax.grid(alpha=0.3)
    ax.set_xlim([0.1, 3.0])
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '01_variance.png'))
    plt.close()

    headers = ['ε'] + MECHANISM_NAMES + [f'{n}(效用)' for n in MECHANISM_NAMES]
    data_rows = []
    for eps in epsilons[::5]:
        row = [f'{eps:.2f}']
        row.append(f'{var_laplace(DELTA_F, eps):.4f}')
        row.append(f'{var_gaussian(DELTA_F, eps, DELTA):.4f}')
        row.append(f'{var_discrete_gaussian(DELTA_F, eps, DELTA):.4f}')
        row.append(f'{var_skellam(DELTA_F, eps):.4f}')
        row.append(f'{var_truncated_laplace(DELTA_F, eps, B_TRUNC):.4f}')
        for i in range(K):
            row.append(f'{theoretical_util_reward_v19(i, eps, 2.0, DELTA, B_TRUNC):.4f}')
        data_rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '01_variance.md'),
                  '五种DP机制方差与期望效用对比', headers, data_rows)
    print("[图表 1] 已保存: 01_variance.png")


# ============================================================
# 图表2：Skellam λ对比图
# ============================================================

def plot_skellam_lambda_comparison():
    """Skellam 机制在**事件级 (ε,δ)-DP 判据**下的精确参数化 λ*(ε) 与方差对比。

    sim 修正：λ* 由 hockey-stick 散度 δ(λ,ε)≤δ_max 标定（非逐点判据），
    与渐近阶 λ* ~ 1/(4ε) 一致；Skellam 方差 2λ* 在 δ 口径下**大于**拉普拉斯/高斯，
    故小查询优势不成立。
    """
    epsilons = np.linspace(0.05, 3.0, 100)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 左图：λ* 与其渐近阶
    ax = axes[0]
    lam_star = [get_correct_skellam_lambda(eps) * DELTA_F for eps in epsilons]
    lam_asymp = [1.0 / (4.0 * eps) for eps in epsilons]
    ax.plot(epsilons, lam_star,
            label=r'事件级标定 $\lambda^\star(\varepsilon)$（$\delta(\lambda,\varepsilon)\leq10^{-5}$）',
            linewidth=2.2, color='#4CAF50')
    ax.plot(epsilons, lam_asymp, label=r'渐近 $\lambda^\star \sim 1/(4\varepsilon)$',
            linewidth=2, color='#E91E63', linestyle='--')
    ax.set_xlabel('隐私预算 ε')
    ax.set_ylabel('Skellam λ')
    ax.set_title('Skellam 机制的事件级参数化及其渐近阶')
    _loc = _PS.pick_legend_loc(ax) if _PS_AVAILABLE else 'best'
    ax.legend(loc=_loc, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
    ax.grid(alpha=0.3)
    ax.set_xlim([0.05, 3.0])

    # 右图：方差对比（Skellam 在 δ 口径下比拉普拉斯/高斯更差）
    ax = axes[1]
    eps_v = np.linspace(0.1, 3.0, 60)
    var_sk = [2.0 * get_correct_skellam_lambda(e) for e in eps_v]
    var_lap = [2.0 / e ** 2 for e in eps_v]
    var_gauss = [calibrate_gaussian_sigma(e, DELTA) ** 2 for e in eps_v]
    ax.plot(eps_v, var_sk, lw=2.2, color='#4CAF50', label=r'Skellam 方差 $2\lambda^\star$')
    ax.plot(eps_v, var_lap, lw=2.2, color='#2196F3', label=r'拉普拉斯方差 $2/\varepsilon^2$')
    ax.plot(eps_v, var_gauss, lw=2.2, color='#FF9800', ls='--',
            label=r'高斯方差 $\sigma^\star(\varepsilon,\delta)^2$')
    ax.set_xlabel('隐私预算 ε')
    ax.set_ylabel('噪声方差（对数坐标）')
    ax.set_title('同一 (ε,δ) 口径下：Skellam 方差不占优')
    _loc = _PS.pick_legend_loc(ax) if _PS_AVAILABLE else 'best'
    ax.legend(loc=_loc, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
    ax.grid(alpha=0.3)
    ax.set_yscale('log')
    ax.set_xlim([0.1, 3.0])

    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '02_skellam_comparison.png'))
    plt.close()

    headers = ['ε', 'λ*（事件级标定）', 'λ 渐近(1/(4ε))', 'Skellam 方差 2λ*',
               '拉普拉斯方差 2/ε²', '高斯方差 σ²', 'δ(λ*,ε) 校验']
    data_rows = []
    for eps in epsilons[::10]:
        ls = get_correct_skellam_lambda(eps)
        la = 1.0 / (4.0 * eps)
        vs = 2.0 * ls
        vl = 2.0 / eps ** 2
        vg = calibrate_gaussian_sigma(eps, DELTA) ** 2
        d_chk = skellam_hs_delta(ls, eps) if ls <= _SKELLAM_EXACT_LAM_MAX else float('nan')
        data_rows.append([f'{eps:.3f}', f'{ls:.4f}', f'{la:.4f}', f'{vs:.4f}',
                          f'{vl:.4f}', f'{vg:.4f}',
                          f'{d_chk:.3e}' if np.isfinite(d_chk) else '（高斯闭式区）'])
    write_data_md(os.path.join(PHOTO_DIR, '02_skellam_comparison.md'),
                  'Skellam 机制事件级 (ε,δ)-DP 参数化与方差对比'
                  '（λ* 由 hockey-stick 判据标定，δ_max=1e-5）', headers, data_rows)
    print("[图表 2] 已保存: 02_skellam_comparison.png")


# ============================================================
# 图表3：计数查询场景（C=10, 100, 5000）
# ============================================================

def plot_count_query_scenario():
    C_values = [10, 100, 5000]
    scenarios = []
    for C in C_values:
        scenarios.append((f'C={C}', *generate_stationary_scenario(N_ROUNDS, C_fixed=C)))

    all_results = {}
    for name, qc, eps, alphas_arr in scenarios:
        print(f"  计数查询场景 {name}...")
        res = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
        all_results[name] = res
        print_scenario_results(res, f"计数查询场景 ({name})")
        paired_ttest_results(res)

    fig, ax = plt.subplots(figsize=(22, 10))
    x = np.arange(len(C_values))
    n_algos = len(ALGO_LABELS)
    width = 0.08
    for i, label in enumerate(ALGO_LABELS):
        means = [all_results[f'C={C}'][label].sum(axis=1).mean() for C in C_values]
        stds = [all_results[f'C={C}'][label].sum(axis=1).std() for C in C_values]
        offset = (i - (n_algos - 1) / 2) * width
        ax.bar(x + offset, means, width=width, label=label, color=ALGO_COLORS[i],
               edgecolor='white', linewidth=0.6, yerr=stds,
               capsize=2, error_kw={'linewidth': 0.9})
    ax.set_xlabel('查询规模 $C$')
    ax.set_ylabel('累计奖励（$T=2000$ 轮）')
    delta_label = sci_notation_latex(DELTA)
    ax.set_title(f'计数查询场景'
                 f'($\\epsilon$=1.0, $\\delta$={delta_label}, B={B_TRUNC})')
    ax.set_xticks(x)
    ax.set_xticklabels([f'$C$={c}' for c in C_values])
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.85)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    plt.savefig(os.path.join(PHOTO_DIR, '03_count_query.png'))
    plt.close()

    headers = ['算法'] + [f'C={c}' for c in C_values]
    data_rows = []
    for label in ALGO_LABELS:
        row = [label]
        for C in C_values:
            m = all_results[f'C={C}'][label].sum(axis=1).mean()
            s = all_results[f'C={C}'][label].sum(axis=1).std()
            row.append(f'{m:.2f} ± {s:.2f}')
        data_rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '03_count_query.md'),
                  '计数查询场景累计奖励对比', headers, data_rows)
    print("[图表 3] 已保存: 03_count_query.png")
    return all_results


# ============================================================
# 图表4：均值查询场景
# ============================================================

def plot_mean_query_scenario():
    print("  均值查询场景...")
    qc, eps, alphas_arr = generate_mean_query_scenario(N_ROUNDS)
    results = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                 B_TRUNC, SIGMA_EST)
    plot_four_panel(results, '均值查询场景', '04_mean_query.png',
                    show_mechanism_sel='LinUCB')
    print_scenario_results(results, "均值查询场景")
    paired_ttest_results(results)

    final_means = [results[name].sum(axis=1).mean() for name in ALGO_LABELS]
    final_stds = [results[name].sum(axis=1).std() for name in ALGO_LABELS]
    headers = ['指标'] + ALGO_LABELS
    data_rows = [
        ['累计奖励均值'] + [f'{v:.2f}' for v in final_means],
        ['累计奖励标准差'] + [f'{v:.2f}' for v in final_stds],
    ]
    write_data_md(os.path.join(PHOTO_DIR, '04_mean_query.md'),
                  '均值查询场景累计奖励对比', headers, data_rows)
    print("[图表 4] 已保存: 04_mean_query.png")
    return results


# ============================================================
# 图表5：非平稳ε突变场景
# ============================================================

def plot_nonstationary_eps_scenario():
    print("  非平稳ε突变场景...")
    qc, eps, alphas_arr = generate_nonstationary_eps_scenario(N_ROUNDS)
    results = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                 B_TRUNC, SIGMA_EST)
    plot_four_panel(results, '非平稳隐私预算场景', '05_nonstationary_eps.png',
                    show_phase_line=True, phase_point=1000,
                    phase_label='ε: 1.0→0.1', show_mechanism_sel='LinUCB')
    print_scenario_results(results, "非平稳ε突变场景")
    paired_ttest_results(results)

    headers = ['算法', 'Phase1累计(ε=1.0)', 'Phase2累计(ε=0.1)', '总累计奖励']
    data_rows = []
    for label in ALGO_LABELS:
        p1 = results[label][:, :1000].sum(axis=1).mean()
        p2 = results[label][:, 1000:].sum(axis=1).mean()
        total_mean = results[label].sum(axis=1).mean()
        total_std = results[label].sum(axis=1).std()
        data_rows.append([label, f'{p1:.2f}', f'{p2:.2f}', f'{total_mean:.2f} ± {total_std:.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '05_nonstationary_eps.md'),
                  '非平稳隐私预算场景累计奖励对比', headers, data_rows)
    print("[图表 5] 已保存: 05_nonstationary_eps.png")
    return results


# ============================================================
# 图表6：动态α反转场景
# ============================================================

def plot_dynamic_alpha_scenario():
    print("  动态α反转场景...")
    qc, eps, alphas_arr = generate_dynamic_alpha_scenario(N_ROUNDS)
    results = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                 B_TRUNC, SIGMA_EST)
    plot_four_panel(results, '动态权重反转场景', '06_dynamic_alpha.png',
                    show_phase_line=True, phase_point=1000,
                    phase_label='α:0.8→0.2\nε:1.0→0.01',
                    show_mechanism_sel='DP-BayesTS')
    print_scenario_results(results, "动态α反转场景")
    paired_ttest_results(results)

    headers = ['算法', 'Phase1累计(α=0.8)', 'Phase2累计(α=0.2)', '总累计奖励']
    data_rows = []
    for label in ALGO_LABELS:
        p1 = results[label][:, :1000].sum(axis=1).mean()
        p2 = results[label][:, 1000:].sum(axis=1).mean()
        total_mean = results[label].sum(axis=1).mean()
        total_std = results[label].sum(axis=1).std()
        data_rows.append([label, f'{p1:.2f}', f'{p2:.2f}', f'{total_mean:.2f} ± {total_std:.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '06_dynamic_alpha.md'),
                  '动态权重反转场景累计奖励对比', headers, data_rows)
    print("[图表 6] 已保存: 06_dynamic_alpha.png")
    return results


# ============================================================
# 图表7：Adult数据集场景
# ============================================================

def plot_adult_scenario():
    print("  Adult数据集场景...")
    adult_path = os.path.join(DATA_DIR, 'adult.csv')
    qc, eps, alphas_arr = generate_real_count_queries(
        adult_path, 'age', N_ROUNDS, eps_fixed=1.0, seed=42, alpha_fixed=0.8)
    print(f"    查询规模范围: [{qc.min():.0f}, {qc.max():.0f}], 均值={qc.mean():.0f}")
    results = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                 B_TRUNC, SIGMA_EST,
                                 scale_factory=make_real_scale_factory(adult_path, 'age', N_ROUNDS))
    plot_four_panel(results, ' Adult数据集场景', '07_real_adult.png',
                    show_mechanism_sel='LinUCB')
    print_scenario_results(results, "Adult数据集场景")
    paired_ttest_results(results)

    final_means = [results[name].sum(axis=1).mean() for name in ALGO_LABELS]
    final_stds = [results[name].sum(axis=1).std() for name in ALGO_LABELS]
    headers = ['指标'] + ALGO_LABELS
    data_rows = [
        ['累计奖励均值'] + [f'{v:.2f}' for v in final_means],
        ['累计奖励标准差'] + [f'{v:.2f}' for v in final_stds],
    ]
    write_data_md(os.path.join(PHOTO_DIR, '07_real_adult.md'),
                  ' Adult数据集场景累计奖励对比', headers, data_rows)
    print("[图表 7] 已保存: 07_real_adult.png")
    return results


# ============================================================
# 图表8：复合非平稳场景
# ============================================================

def plot_composite_nonstationary_scenario():
    print("  复合非平稳场景...")
    adult_path = os.path.join(DATA_DIR, 'adult.csv')
    qc, eps, alphas_arr = generate_composite_nonstationary_scenario(N_ROUNDS, adult_path, seed=42)
    print(f"    Phase1查询范围: [{qc[:1000].min():.0f}, {qc[:1000].max():.0f}], "
          f"Phase2查询范围: [{qc[1000:].min():.0f}, {qc[1000:].max():.0f}]")
    results = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                 B_TRUNC, SIGMA_EST)
    plot_four_panel(results, '复合非平稳场景', '08_composite_nonstationary.png',
                    show_phase_line=True, phase_point=1000,
                    phase_label='ε:1.0→0.3\n查询分布变化',
                    show_mechanism_sel='DP-BayesTS')
    print_scenario_results(results, "复合非平稳场景")
    paired_ttest_results(results)

    headers = ['算法', 'Phase1累计', 'Phase2累计', '总累计奖励']
    data_rows = []
    for label in ALGO_LABELS:
        p1 = results[label][:, :1000].sum(axis=1).mean()
        p2 = results[label][:, 1000:].sum(axis=1).mean()
        total_mean = results[label].sum(axis=1).mean()
        total_std = results[label].sum(axis=1).std()
        data_rows.append([label, f'{p1:.2f}', f'{p2:.2f}', f'{total_mean:.2f} ± {total_std:.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '08_composite_nonstationary.md'),
                  '复合非平稳场景累计奖励对比', headers, data_rows)
    print("[图表 8] 已保存: 08_composite_nonstationary.png")
    return results


# ============================================================
# 图表9：多真实数据集对比
# ============================================================

def plot_multi_real_dataset_scenario():
    datasets = [
        ('IoT', os.path.join(DATA_DIR, 'iot_sensor.csv'), 'temperature'),
        ('Healthcare', os.path.join(DATA_DIR, 'healthcare.csv'), 'heart_rate'),
    ]

    all_results = {}
    for ds_name, ds_path, col_name in datasets:
        print(f"  {ds_name}数据集场景...")
        try:
            qc, eps, alphas_arr = generate_real_count_queries(
                ds_path, col_name, N_ROUNDS, eps_fixed=1.0, seed=42, alpha_fixed=0.8)
            print(f"    查询规模范围: [{qc.min():.0f}, {qc.max():.0f}], 均值={qc.mean():.0f}")
            res = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                     B_TRUNC, SIGMA_EST,
                                     scale_factory=make_real_scale_factory(ds_path, col_name, N_ROUNDS))
            all_results[ds_name] = res
            print_scenario_results(res, f"{ds_name}数据集场景")
            paired_ttest_results(res)
        except Exception as e:
            print(f"    [警告] {ds_name}数据集加载失败: {e}")
            try:
                df = pd.read_csv(ds_path)
                df.columns = df.columns.str.strip()
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_cols:
                    col_name = numeric_cols[0]
                    print(f"    尝试使用列 '{col_name}'...")
                    qc, eps, alphas_arr = generate_real_count_queries(
                        ds_path, col_name, N_ROUNDS, eps_fixed=1.0, seed=42, alpha_fixed=0.8)
                    print(f"    查询规模范围: [{qc.min():.0f}, {qc.max():.0f}], 均值={qc.mean():.0f}")
                    res = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                             B_TRUNC, SIGMA_EST,
                                             scale_factory=make_real_scale_factory(ds_path, col_name, N_ROUNDS))
                    all_results[ds_name] = res
                    print_scenario_results(res, f"{ds_name}数据集场景")
                    paired_ttest_results(res)
                else:
                    print(f"    [错误] {ds_name}数据集无数值列")
            except Exception as e2:
                print(f"    [错误] {ds_name}数据集加载最终失败: {e2}")

    if not all_results:
        print("[图表 9] 跳过：无可用数据集")
        return {}

    available_ds = list(all_results.keys())
    fig, axes = plt.subplots(1, len(available_ds), figsize=(8 * len(available_ds), 8))
    if len(available_ds) == 1:
        axes = [axes]

    for idx, ds_name in enumerate(available_ds):
        ax = axes[idx]
        res = all_results[ds_name]
        final_means = [res[name].sum(axis=1).mean() for name in ALGO_LABELS]
        final_stds = [res[name].sum(axis=1).std() for name in ALGO_LABELS]
        bars = ax.bar(ALGO_LABELS, final_means, color=ALGO_COLORS,
                      edgecolor='black', alpha=0.85, yerr=final_stds,
                      capsize=4, error_kw={'linewidth': 1.2})
        ax.set_ylabel('累计奖励')
        ax.set_title(f'{ds_name}数据集：最终累计奖励')
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, final_means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{val:.0f}', ha='center', va='bottom', fontsize=6)
        plt.setp(ax.get_xticklabels(), rotation=25, ha='right', fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '09_real_multi.png'))
    plt.close()

    headers = ['算法'] + [f'{ds}(均值±标准差)' for ds in available_ds]
    data_rows = []
    for label in ALGO_LABELS:
        row = [label]
        for ds_name in available_ds:
            m = all_results[ds_name][label].sum(axis=1).mean()
            s = all_results[ds_name][label].sum(axis=1).std()
            row.append(f'{m:.2f} ± {s:.2f}')
        data_rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '09_real_multi.md'),
                  '多真实数据集累计奖励对比', headers, data_rows)
    print("[图表 9] 已保存: 09_real_multi.png")
    return all_results


# ============================================================
# 图表10：综合性能对比
# ============================================================

def plot_comprehensive_comparison():
    """综合性能对比（15 算法，N_SEEDS seeds，bootstrap 95% CI + 逐场景配对t检验）"""
    print("  综合性能对比...")

    scenarios = [
        ('S1: C=10', generate_stationary_scenario(N_ROUNDS, C_fixed=10)),
        ('S2: C=100', generate_stationary_scenario(N_ROUNDS, C_fixed=100)),
        ('S3: C=5000', generate_stationary_scenario(N_ROUNDS, C_fixed=5000)),
        ('S4: 均值查询', generate_mean_query_scenario(N_ROUNDS)),
        ('S5: ε突变', generate_nonstationary_eps_scenario(N_ROUNDS)),
        ('S6: α反转', generate_dynamic_alpha_scenario(N_ROUNDS)),
        ('S7: α=0.5', generate_alpha_half_scenario(N_ROUNDS)),
    ]

    adult_path = os.path.join(DATA_DIR, 'adult.csv')
    try:
        qc_adult, eps_adult, alphas_adult = generate_real_count_queries(
            adult_path, 'age', N_ROUNDS, eps_fixed=1.0, seed=42)
        scenarios.append(('S8: Adult', (qc_adult, eps_adult, alphas_adult)))
    except Exception as e:
        print(f"    [警告] Adult场景跳过: {e}")

    try:
        qc_comp, eps_comp, alphas_comp = generate_composite_nonstationary_scenario(
            N_ROUNDS, adult_path, seed=42)
        scenarios.append(('S9: 复合非平稳', (qc_comp, eps_comp, alphas_comp)))
    except Exception as e:
        print(f"    [警告] 复合非平稳场景跳过: {e}")

    for ds_name, ds_path, col in [('S10: IoT', os.path.join(DATA_DIR, 'iot_sensor.csv'), 'temperature'),
                                   ('S11: Healthcare', os.path.join(DATA_DIR, 'healthcare.csv'), 'heart_rate')]:
        try:
            df = pd.read_csv(ds_path)
            df.columns = df.columns.str.strip()
            if col not in df.columns:
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                if numeric_cols:
                    col = numeric_cols[0]
            qc, eps_a, alphas_a = generate_real_count_queries(
                ds_path, col, N_ROUNDS, eps_fixed=1.0, seed=42)
            scenarios.append((ds_name, (qc, eps_a, alphas_a)))
        except Exception as e:
            print(f"    [警告] {ds_name}场景跳过: {e}")

    scenarios.append(('S12: 误设平稳', generate_mispecified_scenario(N_ROUNDS)))
    scenarios.append(('S13: 误设非平稳', generate_mispecified_nonstationary_scenario(N_ROUNDS)))

    all_cum_rewards = {}
    per_seed_all = {label: [] for label in ALGO_LABELS}
    for scene_name, (qc, eps, alphas_arr) in scenarios:
        print(f"  综合场景 {scene_name}...")
        real_factory = None
        if scene_name == 'S8: Adult':
            real_factory = make_real_scale_factory(adult_path, 'age', N_ROUNDS)
        elif scene_name == 'S10: IoT':
            real_factory = make_real_scale_factory(os.path.join(DATA_DIR, 'iot_sensor.csv'), 'temperature', N_ROUNDS)
        elif scene_name == 'S11: Healthcare':
            real_factory = make_real_scale_factory(os.path.join(DATA_DIR, 'healthcare.csv'), 'heart_rate', N_ROUNDS)
        if '误设' in scene_name:
            res = run_all_algorithms_biased(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                             B_TRUNC, SIGMA_EST, bias=1.2)
        else:
            res = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                     B_TRUNC, SIGMA_EST, scale_factory=real_factory)
        all_cum_rewards[scene_name] = {
            label: res[label].sum(axis=1).mean() for label in ALGO_LABELS
        }
        for label in ALGO_LABELS:
            per_seed_all[label].append(res[label].sum(axis=1))

    scene_names = list(all_cum_rewards.keys())
    n_scenes = len(scene_names)
    n_algos = len(ALGO_LABELS)
    def _avg_ranks(vals):
        """返回按数值降序的平均名次（并列取平均名次）"""
        n = len(vals)
        order = np.argsort(-np.array(vals, dtype=float), kind='stable')
        ranks = np.zeros(n)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(vals[order[j + 1]] - vals[order[i]]) < 1e-9:
                j += 1
            avg = (i + 1 + j + 1) / 2.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    rank_matrix = np.zeros((n_algos, n_scenes))
    for j, sn in enumerate(scene_names):
        rewards = [all_cum_rewards[sn][label] for label in ALGO_LABELS]
        rank_matrix[:, j] = _avg_ranks(rewards)

    fig, ax = plt.subplots(figsize=(max(16, n_scenes * 1.5), 10))
    im = ax.imshow(rank_matrix, cmap='RdYlGn_r', aspect='auto', vmin=1, vmax=n_algos)
    ax.set_xticks(range(n_scenes))
    ax.set_xticklabels(scene_names, rotation=30, ha='right', fontsize=9)
    ax.set_yticks(range(n_algos))
    ax.set_yticklabels(ALGO_LABELS, fontsize=10)
    # D22 同类修复（2026-12-14）：标题不得写死种子数，否则 seed_extension.py（N_SEEDS=30）
    # 产出的 12_comprehensive.md 仍会自称"15 seeds"。改为按 N_SEEDS 插值。
    ax.set_title(f'算法综合性能排名（1=最优，{N_SEEDS} seeds，15算法）')
    for i in range(n_algos):
        for j in range(n_scenes):
            ax.text(j, i, f'{rank_matrix[i, j]:.1f}', ha='center', va='center',
                    fontsize=10, fontweight='bold',
                    color='white' if rank_matrix[i, j] > n_algos / 2 else 'black')
    plt.colorbar(im, ax=ax, label='排名')
    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '12_comprehensive.png'))
    plt.close()

    headers = ['算法'] + scene_names + ['平均排名']
    data_rows = []
    for i, label in enumerate(ALGO_LABELS):
        row = [label]
        for j in range(n_scenes):
            row.append(f'{rank_matrix[i, j]:.1f}')
        row.append(f'{rank_matrix[i, :].mean():.2f}')
        data_rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '12_comprehensive.md'),
                  f'算法综合性能排名（{N_SEEDS} seeds，15算法，含模型误设场景）', headers, data_rows)

    # bootstrap 95% CI（按场景重抽样种子，计算平均排名分布）
    rng = np.random.RandomState(7)
    boot_avg_ranks = {label: [] for label in ALGO_LABELS}
    for _ in range(500):
        scene_rank_means = {label: [] for label in ALGO_LABELS}
        for j in range(n_scenes):
            idx = rng.randint(0, len(per_seed_all[ALGO_LABELS[0]][j]), size=len(per_seed_all[ALGO_LABELS[0]][j]))
            m = {}
            for label in ALGO_LABELS:
                arr = per_seed_all[label][j]
                m[label] = arr[idx].mean()
            rank_vals = _avg_ranks([m[label] for label in ALGO_LABELS])
            for label in ALGO_LABELS:
                scene_rank_means[label].append(rank_vals[ALGO_LABELS.index(label)])
        for label in ALGO_LABELS:
            boot_avg_ranks[label].append(np.mean(scene_rank_means[label]))

    ci_lines = ["", "### 平均排名的 bootstrap 95% 置信区间（500 次重抽样，每场景对种子重采样）",
                "| 算法 | 平均排名 | 95% CI |", "|---|---|---|"]
    for label in ALGO_LABELS:
        arr = np.array(boot_avg_ranks[label])
        lo, hi = np.percentile(arr, 2.5), np.percentile(arr, 97.5)
        ci_lines.append(f"| {label} | {rank_matrix[ALGO_LABELS.index(label), :].mean():.2f} | [{lo:.2f}, {hi:.2f}] |")

    # 逐场景配对 t 检验：LinUCB vs 5 基线；报告 Holm-Bonferroni 校正与 Cohen's d
    pair_algos = ['DP-BayesTS', 'FixedSkellam', 'SW-LinUCB', 'UCB', 'LinTS']
    raw_p = []
    recs = []
    for j, sn in enumerate(scene_names):
        a = per_seed_all['LinUCB'][j]
        for other in pair_algos:
            b = per_seed_all[other][j]
            t_v, p_v = stats.ttest_rel(a, b)
            diff = a - b
            dz = diff.mean() / (diff.std(ddof=1) + 1e-12)
            recs.append((sn, other, t_v, p_v, dz))
            raw_p.append(p_v)
    # Holm-Bonferroni 校正（step-down）
    order = np.argsort(raw_p)
    m_tests = len(raw_p)
    holm = np.empty(m_tests)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m_tests - rank) * raw_p[idx]
        running = max(running, val)
        holm[idx] = min(1.0, running)
    ci_lines += ["", f"### 逐场景配对 t 检验（每场景 {N_SEEDS} seeds，LinUCB vs 各算法；",
                 "报告 Holm-Bonferroni 校正 p 值与 Cohen's $d_z$）",
                 "| 场景 | " + " | ".join(pair_algos) + " |",
                 "| " + " | ".join(["---"] * (len(pair_algos) + 1)) + " |"]
    for j, sn in enumerate(scene_names):
        cells = []
        for other in pair_algos:
            r = next(x for x in recs if x[0] == sn and x[1] == other)
            cells.append(f"t={r[2]:.2f}, p={r[3]:.1e}, d={r[4]:.2f}")
        ci_lines.append(f"| {sn} | " + " | ".join(cells) + " |")
    ci_lines += ["", "### Holm-Bonferroni 校正后的显著性（全部 %d 项检验）" % m_tests,
                 "| 场景 | 对照算法 | 原始 p | Holm 校正 p | 显著(α=0.05) | Cohen's $d_z$ |",
                 "| " + " | ".join(["---"] * 6) + " |"]
    for i, (sn, other, t_v, p_v, dz) in enumerate(recs):
        ci_lines.append(f"| {sn} | {other} | {p_v:.2e} | {holm[i]:.2e} | "
                        f"{'是' if holm[i] < 0.05 else '否'} | {dz:.2f} |")
    n_sig_raw = int(np.sum(np.array(raw_p) < 0.05))
    n_sig_holm = int(np.sum(holm < 0.05))
    ci_lines.append("")
    ci_lines.append(f"显著性计数：未校正 {n_sig_raw}/{m_tests}，"
                    f"Holm 校正后 {n_sig_holm}/{m_tests}。")

    with io.open(os.path.join(PHOTO_DIR, '12_comprehensive.md'), 'a', encoding='utf-8') as f:
        f.write("\n".join(ci_lines) + "\n")

    print("\n  综合排名（平均排名，越低越好，含 bootstrap CI）:")
    avg_ranks = [(ALGO_LABELS[i], rank_matrix[i, :].mean()) for i in range(n_algos)]
    avg_ranks.sort(key=lambda x: x[1])
    for label, avg in avg_ranks:
        arr = np.array(boot_avg_ranks[label])
        lo, hi = np.percentile(arr, 2.5), np.percentile(arr, 97.5)
        print(f"    {label:20s}: {avg:.2f}  [{lo:.2f}, {hi:.2f}]")
    print()
    print("[图表 10] 已保存: 10_comprehensive.png")

# ============================================================
# 图表11：模型误设场景详细对比（恒定参数）
# ============================================================

def plot_model_misspecification_scenario():
    """模型误设场景：恒定参数，噪声方差偏大20%"""
    print("  模型误设场景（恒定参数）...")
    qc, eps, alphas_arr = generate_mispecified_scenario(N_ROUNDS, C_fixed=100, eps_fixed=1.0, alpha_fixed=0.8)
    results = run_all_algorithms_biased(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                         B_TRUNC, SIGMA_EST, bias=1.2)
    plot_four_panel(results, '模型误设场景（σ偏大20%）', '10_model_misspec.png',
                    show_mechanism_sel='LinUCB')
    print_scenario_results(results, "模型误设场景（恒定参数）")
    paired_ttest_results(results)

    headers = ['算法', '累计奖励均值', '累计奖励标准差']
    data_rows = []
    for label in ALGO_LABELS:
        m = results[label].sum(axis=1).mean()
        s = results[label].sum(axis=1).std()
        data_rows.append([label, f'{m:.2f}', f'{s:.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '10_model_misspec.md'),
                  '模型误设场景（恒定参数）累计奖励对比', headers, data_rows)
    print("[图表 11] 已保存: 11_model_misspec.png")
    return results


def plot_model_misspecification_nonstationary_scenario():
    """模型误设非平稳场景"""
    print("  模型误设非平稳场景...")
    qc, eps, alphas_arr = generate_mispecified_nonstationary_scenario(N_ROUNDS)
    results = run_all_algorithms_biased(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                         B_TRUNC, SIGMA_EST, bias=1.2)
    plot_four_panel(results, '模型误设非平稳场景（σ偏大20%）', '11_model_misspec_ns.png',
                    show_phase_line=True, phase_point=1000,
                    phase_label='ε: 1.0→0.1\n模型误设', show_mechanism_sel='LinUCB')
    print_scenario_results(results, "模型误设非平稳场景")
    paired_ttest_results(results)

    headers = ['算法', 'Phase1累计', 'Phase2累计', '总累计奖励']
    data_rows = []
    for label in ALGO_LABELS:
        p1 = results[label][:, :1000].sum(axis=1).mean()
        p2 = results[label][:, 1000:].sum(axis=1).mean()
        total_mean = results[label].sum(axis=1).mean()
        total_std = results[label].sum(axis=1).std()
        data_rows.append([label, f'{p1:.2f}', f'{p2:.2f}', f'{total_mean:.2f} ± {total_std:.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '11_model_misspec_ns.md'),
                  '模型误设非平稳场景累计奖励对比', headers, data_rows)
    print("[图表 12] 已保存: 12_model_misspec_ns.png")
    return results


# ============================================================
#  新增：图表13 - 累积遗憾分析
# ============================================================

def plot_cumulative_regret_analysis():
    """累积遗憾分析：在多个场景下展示各算法的累积遗憾曲线"""
    print("  累积遗憾分析...")

    scenarios = [
        ('C=100平稳', generate_stationary_scenario(N_ROUNDS, C_fixed=100)),
        ('ε突变', generate_nonstationary_eps_scenario(N_ROUNDS)),
        ('α反转', generate_dynamic_alpha_scenario(N_ROUNDS)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    colors_map = dict(zip(ALGO_LABELS, ALGO_COLORS))

    regret_curves_by_scene = {}
    for idx, (scene_name, (qc, eps, alphas_arr)) in enumerate(scenarios):
        print(f"  遗憾分析: {scene_name}...")
        results = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                     B_TRUNC, SIGMA_EST)
        oracle_rewards = compute_oracle_rewards(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC)

        ax = axes[idx]
        for name in ALGO_LABELS:
            # 计算每seed的累积遗憾，取平均
            regret_per_seed = np.zeros((N_SEEDS, N_ROUNDS))
            for s in range(N_SEEDS):
                regret_per_seed[s] = compute_cumulative_regret(
                    results[name][s], oracle_rewards[s])
            mean_regret = regret_per_seed.mean(axis=0)
            std_regret = regret_per_seed.std(axis=0)

            lw = 2.5 if name in ['LinUCB', 'DP-BayesTS', 'Theoretical-Oracle', 'SW-LinUCB'] else 1.2
            ls = '--' if name == 'Theoretical-Oracle' else '-'
            ax.plot(mean_regret, label=name, color=colors_map[name],
                    linewidth=lw, linestyle=ls)

        regret_curves_by_scene[scene_name] = {
            name: np.mean(
                np.array([compute_cumulative_regret(results[name][s], oracle_rewards[s])
                          for s in range(N_SEEDS)]), axis=0)
            for name in ALGO_LABELS}
        ax.set_xlabel('轮次 t')
        ax.set_ylabel('累积遗憾 $R_T$')
        ax.set_title(f'累积遗憾：{scene_name}')
        ax.grid(alpha=0.3)

    # [v10] 15 条算法图例原为 3×5 小图例置于每个子图轴内，压住全部遗憾曲线；
    #       改为整图底部共用一份（ncol=8 → 2 行）
    handles, labels = axes[0].get_legend_handles_labels()
    if _PS_AVAILABLE:
        _PS.legend_below_fig(fig, handles, labels, ncol=8, dy=0.01)
    else:
        fig.legend(handles, labels, loc='lower center', ncol=8,
                   frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    plt.savefig(os.path.join(PHOTO_DIR, '13_cumulative_regret.png'))
    plt.close()

    # 生成数据文件
    # v4：保存单次累积遗憾曲线的检查点，避免重复累加

    ck_points = [250, 500, 1000, 1500, 2000]
    ck_headers = ['算法'] + [f'R({p})' for p in ck_points] + [f'R({p})/{p}' for p in ck_points]
    ck_rows = []
    base_curves = regret_curves_by_scene.get('C=100平稳', {})
    for label in ALGO_LABELS:
        curve = base_curves[label]
        ck_rows.append([label] + [f'{curve[p - 1]:.2f}' for p in ck_points]
                       + [f'{curve[p - 1] / p:.4f}' for p in ck_points])
    # 种子数必须由 N_SEEDS 生成：此处曾硬编码 "10 seeds"，而曲线来自 N_SEEDS=15
    # 的主排名运行，标题与数据口径不一致（交付目录 results/tables 里的副本被手工改成 15，
    # 说明当时只改了落盘文件、没改生成器）。改为一律取 N_SEEDS，杜绝复发。
    write_data_md(os.path.join(PHOTO_DIR, '13_regret_checkpoints.md'),
                  f'累积遗憾检查点（R_T 与 R_T/T，C=100 平稳场景，{N_SEEDS} seeds 均值）',
                  ck_headers, ck_rows)

    headers = ['算法', 'C=100平稳', 'ε突变', 'α反转']
    data_rows = []
    for name in ALGO_LABELS:
        row = [name]
        for scene_name, (qc, eps, alphas_arr) in scenarios:
            results_single = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                                 B_TRUNC, SIGMA_EST)
            oracle_rew = compute_oracle_rewards(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC)
            final_regret = np.mean([
                compute_cumulative_regret(results_single[name][s], oracle_rew[s])[-1]
                for s in range(N_SEEDS)
            ])
            row.append(f'{final_regret:.2f}')
        data_rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '13_cumulative_regret.md'),
                  '累积遗憾分析（最终遗憾）', headers, data_rows)
    print("[图表 13] 已保存: 13_cumulative_regret.png")


# ============================================================
#  新增：图表14 - 梯度误设实验
# ============================================================

def plot_gradient_misspecification_experiment():
    """
    梯度误设实验：在不同偏差因子下测试Oracle和LinUCB的性能退化。
    使用 C=100, ε=1.0 平稳场景。
    """
    print("  梯度误设实验...")
    bias_factors = BIAS_FACTORS
    n_biases = len(bias_factors)

    # 只测试关键算法
    key_algos = ['Random', 'LinUCB', 'DP-BayesTS', 'Continuous-Oracle', 'Theoretical-Oracle']

    # 存储结果
    algo_cum_rewards = {name: np.zeros(n_biases) for name in key_algos}
    algo_cum_stds = {name: np.zeros(n_biases) for name in key_algos}

    qc, eps, alphas_arr = generate_stationary_scenario(N_ROUNDS, C_fixed=100, eps_fixed=1.0)

    for b_idx, bias in enumerate(bias_factors):
        print(f"    偏差因子={bias:.1f}...")
        if abs(bias - 1.0) < 0.01:
            # 无误设：使用正常采样
            results = run_all_algorithms(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                         B_TRUNC, SIGMA_EST)
        else:
            # 有误设：使用有偏采样
            results = run_all_algorithms_biased(qc, eps, alphas_arr, DELTA, N_ROUNDS, N_SEEDS,
                                                 B_TRUNC, SIGMA_EST, bias=bias)

        for name in key_algos:
            cum = results[name].sum(axis=1)
            algo_cum_rewards[name][b_idx] = cum.mean()
            algo_cum_stds[name][b_idx] = cum.std()

    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    colors_map = dict(zip(ALGO_LABELS, ALGO_COLORS))

    # 左图：累计奖励 vs 偏差因子
    ax = axes[0]
    for name in key_algos:
        lw = 2.5 if name in ['LinUCB', 'Theoretical-Oracle'] else 1.5
        ls = '--' if name == 'Theoretical-Oracle' else '-'
        ax.errorbar(bias_factors, algo_cum_rewards[name], yerr=algo_cum_stds[name],
                    label=name, color=colors_map[name], linewidth=lw, linestyle=ls,
                    marker='o', capsize=4)
    ax.set_xlabel('偏差因子 (bias)')
    ax.set_ylabel('累计奖励 (T=2000轮)')
    ax.set_title('梯度误设实验：累计奖励 vs 偏差因子')
    ax.grid(alpha=0.3)

    # 右图：相对性能退化（相对于bias=1.0的基准）
    ax = axes[1]
    for name in key_algos:
        base = algo_cum_rewards[name][0]  # bias=1.0时的基准
        if base > 0:
            rel_perf = algo_cum_rewards[name] / base * 100
        else:
            rel_perf = np.ones(n_biases) * 100
        lw = 2.5 if name in ['LinUCB', 'Theoretical-Oracle'] else 1.5
        ls = '--' if name == 'Theoretical-Oracle' else '-'
        ax.plot(bias_factors, rel_perf, label=name, color=colors_map[name],
                linewidth=lw, linestyle=ls, marker='o')
    ax.set_xlabel('偏差因子 (bias)')
    ax.set_ylabel('相对性能（%）')
    ax.set_title('梯度误设实验：相对性能退化')
    ax.axhline(y=100, color='gray', linestyle=':', alpha=0.5)
    ax.grid(alpha=0.3)

    # [v10] 两条子图的曲线都横贯全宽，轴内四角均有线穿过；改为图底共用一份
    handles, labels = axes[0].get_legend_handles_labels()
    if _PS_AVAILABLE:
        _PS.legend_below_fig(fig, handles, labels, ncol=5, dy=0.012)
    else:
        fig.legend(handles, labels, loc='lower center', ncol=5,
                   frameon=False, bbox_to_anchor=(0.5, 0.012))
    fig.tight_layout(rect=(0, 0.125, 1, 1))
    plt.savefig(os.path.join(PHOTO_DIR, '14_gradient_misspec.png'))
    plt.close()

    # 数据文件
    headers = ['算法'] + [f'bias={b:.1f}' for b in bias_factors]
    data_rows = []
    for name in key_algos:
        row = [name]
        for b_idx in range(n_biases):
            row.append(f'{algo_cum_rewards[name][b_idx]:.2f} ± {algo_cum_stds[name][b_idx]:.2f}')
        data_rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '14_gradient_misspec.md'),
                  '梯度误设实验累计奖励对比', headers, data_rows)
    print("[图表 14] 已保存: 14_gradient_misspec.png")


# ============================================================
#  新增：图表15 - 超参数敏感性实验
# ============================================================

def plot_hyperparameter_sensitivity():
    """
    超参数敏感性实验：在 C=100, ε=1.0 平稳场景下，
    分别扫描 α、Ridge λ、SW窗口 W。
    """
    print("  超参数敏感性实验...")
    qc, eps, alphas_arr = generate_stationary_scenario(N_ROUNDS, C_fixed=100, eps_fixed=1.0)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))

    # ---- 扫描1: α（utility weight）----
    print("    扫描α...")
    ax = axes[0]
    alpha_values = HP_ALPHA_VALUES
    linucb_rewards = []
    linucb_stds = []

    for alpha_val in alpha_values:
        # 修改alphas_arr
        alpha_arr_sweep = np.full(N_ROUNDS, alpha_val)
        rew, _ = run_linucb(qc, eps, alpha_arr_sweep, DELTA, N_ROUNDS, n_seeds=N_SEEDS,
                            alpha_param=ALPHA_PARAM_LIN, B=B_TRUNC, sigma_est=SIGMA_EST)
        cum = rew.sum(axis=1)
        linucb_rewards.append(cum.mean())
        linucb_stds.append(cum.std())

    ax.errorbar(alpha_values, linucb_rewards, yerr=linucb_stds,
                color='#E91E63', linewidth=2, marker='o', capsize=4, label='LinUCB')
    ax.set_xlabel('α (效用权重)')
    ax.set_ylabel('累计奖励 (T=2000轮)')
    ax.set_title('超参数敏感性：α扫描')
    _loc = _PS.pick_legend_loc(ax) if _PS_AVAILABLE else 'best'
    ax.legend(loc=_loc, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
    ax.grid(alpha=0.3)

    # ---- 扫描2: Ridge λ ----
    print("    扫描Ridge λ...")
    ax = axes[1]
    ridge_values = HP_RIDGE_VALUES
    linucb_rewards_ridge = []
    linucb_stds_ridge = []

    for ridge_val in ridge_values:
        rew, _ = run_linucb(qc, eps, alphas_arr, DELTA, N_ROUNDS, n_seeds=N_SEEDS,
                            alpha_param=ALPHA_PARAM_LIN, B=B_TRUNC, sigma_est=SIGMA_EST,
                            ridge_lambda=ridge_val)
        cum = rew.sum(axis=1)
        linucb_rewards_ridge.append(cum.mean())
        linucb_stds_ridge.append(cum.std())

    ax.errorbar(ridge_values, linucb_rewards_ridge, yerr=linucb_stds_ridge,
                color='#4CAF50', linewidth=2, marker='s', capsize=4, label='LinUCB')
    ax.set_xlabel('Ridge λ')
    ax.set_ylabel('累计奖励 (T=2000轮)')
    ax.set_title('超参数敏感性：Ridge λ扫描')
    ax.set_xscale('log')
    _loc = _PS.pick_legend_loc(ax) if _PS_AVAILABLE else 'best'
    ax.legend(loc=_loc, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
    ax.grid(alpha=0.3)

    # ---- 扫描3: SW窗口 W ----
    print("    扫描SW窗口 W...")
    ax = axes[2]
    window_values = HP_SW_WINDOW_VALUES
    sw_rewards = []
    sw_stds = []

    for w_val in window_values:
        rew, _ = run_sw_linucb(qc, eps, alphas_arr, DELTA, N_ROUNDS, n_seeds=N_SEEDS,
                               alpha_param=ALPHA_PARAM_LIN, B=B_TRUNC, sigma_est=SIGMA_EST,
                               window=w_val)
        cum = rew.sum(axis=1)
        sw_rewards.append(cum.mean())
        sw_stds.append(cum.std())

    ax.errorbar(window_values, sw_rewards, yerr=sw_stds,
                color='#FF5722', linewidth=2, marker='^', capsize=4, label='SW-LinUCB')
    ax.set_xlabel('滑动窗口大小 W')
    ax.set_ylabel('累计奖励 (T=2000轮)')
    ax.set_title('超参数敏感性：SW窗口W扫描')
    _loc = _PS.pick_legend_loc(ax) if _PS_AVAILABLE else 'best'
    ax.legend(loc=_loc, frameon=True, facecolor='white', framealpha=0.88, edgecolor='none')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '15_hyperparameter_sensitivity.png'))
    plt.close()

    # 数据文件
    # α数据
    headers_alpha = ['α', 'LinUCB累计奖励', 'LinUCB标准差']
    data_alpha = []
    for i, a in enumerate(alpha_values):
        data_alpha.append([f'{a:.2f}', f'{linucb_rewards[i]:.2f}', f'{linucb_stds[i]:.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '15_hp_alpha.md'),
                  '超参数敏感性：α扫描', headers_alpha, data_alpha)

    # Ridge数据
    headers_ridge = ['Ridge λ', 'LinUCB累计奖励', 'LinUCB标准差']
    data_ridge = []
    for i, r in enumerate(ridge_values):
        data_ridge.append([f'{r:.2f}', f'{linucb_rewards_ridge[i]:.2f}', f'{linucb_stds_ridge[i]:.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '15_hp_ridge.md'),
                  '超参数敏感性：Ridge λ扫描', headers_ridge, data_ridge)

    # SW窗口数据
    headers_sw = ['SW窗口W', 'SW-LinUCB累计奖励', 'SW-LinUCB标准差']
    data_sw = []
    for i, w in enumerate(window_values):
        data_sw.append([f'{w}', f'{sw_rewards[i]:.2f}', f'{sw_stds[i]:.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '15_hp_sw_window.md'),
                  '超参数敏感性：SW窗口W扫描', headers_sw, data_sw)

    print("[图表 15] 已保存: 15_hyperparameter_sensitivity.png")


# ============================================================
# 快速验证函数
# ============================================================


# ============================================================
#  新增：5.15 强隐私小查询场景 + 5.16 特征消融 + 机制选择频率
# ============================================================

def run_linucb_features(qc, eps, alphas, delta, n_rounds, n_seeds, d, feature_mode='full',
                        B=None, sigma_est=1.0):
    """带隐私合规掩蔽的 LinUCB，支持不同特征维度（8/4/2 维）"""
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        normalizer = FeatureNormalizer(d)
        A_inv = [np.eye(d) / (1.0 + RIDGE_LAMBDA) for _ in range(K)]
        b_vec = [np.zeros(d) for _ in range(K)]
        for t in range(n_rounds):
            q_t = qc[t]
            eps_t = eps[t]
            C_est = scale_est.current()
            if feature_mode == 'full':
                x_raw = build_context(C_est, eps_t)
            elif feature_mode == 'medium':
                log_t = np.log(C_est + 1)
                x_raw = np.array([1.0, log_t, eps_t, 1.0 / eps_t])
            else:
                x_raw = np.array([1.0, eps_t])
            x_t = normalizer.update_and_normalize(x_raw)
            mask = legal_arm_mask(eps_t, B)
            ucb = np.full(K, -np.inf)
            for a in range(K):
                if not mask[a]:
                    continue
                theta = A_inv[a] @ b_vec[a]
                ucb[a] = theta @ x_t + ALPHA_PARAM_LIN * np.sqrt(x_t @ A_inv[a] @ x_t)
            arm = int(np.argmax(ucb))
            noise = sample_noise(arm, DELTA_F, eps_t, delta, B, size=1)[0]
            scale_est.update(released_value(q_t, arm, noise))
            noise_eval = sample_noise(arm, DELTA_F, eps_t, delta, B, size=1)[0]
            r = compute_reward(noise_eval, C_est, eps_t, delta, alphas[t], arm, B)
            A_inv[arm] = woodbury_update(A_inv[arm], x_t)
            b_vec[arm] += r * x_t
            all_rewards[seed, t] = r
            all_selections[seed, t] = arm
    return all_rewards, all_selections


def run_strong_privacy_experiment():
    """6.16 强隐私小查询场景（ε=0.1, C=1）：合法机制集合与各算法表现（含合法掩蔽）"""
    print("  强隐私小查询场景（ε=0.1, C=1）...")
    eps_fixed, C_fixed, alpha_fixed = 0.1, 1, 0.8
    qc = np.full(N_ROUNDS, C_fixed)
    eps = np.full(N_ROUNDS, eps_fixed)
    alphas = np.full(N_ROUNDS, alpha_fixed)
    results = run_all_algorithms(qc, eps, alphas, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)

    names = ALGO_LABELS
    means = {n: results[n].sum(axis=1).mean() for n in names}
    stds = {n: results[n].sum(axis=1).std() for n in names}

    headers = ['算法', '累计奖励均值', '累计奖励标准差']
    rows = [[n, f'{means[n]:.2f}', f'{stds[n]:.2f}'] for n in names]
    write_data_md(os.path.join(PHOTO_DIR, '17_strong_privacy.md'),
                  '强隐私小查询场景（ε=0.1, C=1）累计奖励对比', headers, rows)

    fig, ax = plt.subplots(figsize=(12, 7))
    # [v10] 逐柱绘制以带出算法名，使 15 项图例能移到图底 —— 原图例浮于轴内右侧，
    #       压住 ETC/UCB/SW-LinUCB 等柱体
    for _i, _n in enumerate(names):
        ax.bar(_i, means[_n], color=ALGO_COLORS[_i], edgecolor='white', linewidth=0.6,
               label=_n, yerr=stds[_n], capsize=4, error_kw={'linewidth': 0.9},
               alpha=0.92)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel('累计奖励 (T=2000)')
    ax.set_title('强隐私小查询场景 (ε=0.1, C=1)：自适应截断拉普拉斯接近 Oracle')
    ax.grid(axis='y', alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=12)
    if _PS_AVAILABLE:
        _PS.legend_below_fig(fig, *ax.get_legend_handles_labels(), ncol=8, dy=0.012)
    else:
        _h, _l = ax.get_legend_handles_labels()
        fig.legend(_h, _l, loc='lower center', ncol=8, frameon=False,
                   bbox_to_anchor=(0.5, 0.012))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    plt.savefig(os.path.join(PHOTO_DIR, '17_strong_privacy.png'))
    plt.close()

    lin_sel = results['LinUCB_sel']
    orc_sel = results['Theoretical-Oracle_sel']
    lin_freq = np.bincount(lin_sel.flatten(), minlength=K) / lin_sel.size
    orc_freq = np.bincount(orc_sel.flatten(), minlength=K) / orc_sel.size
    freq_headers = ['算法'] + MECHANISM_NAMES
    freq_rows = [
        ['LinUCB'] + [f'{100 * x:.2f}%' for x in lin_freq],
        ['Theoretical-Oracle'] + [f'{100 * x:.2f}%' for x in orc_freq],
    ]
    write_data_md(os.path.join(PHOTO_DIR, '17_strong_privacy_selection.md'),
                  '强隐私场景机制选择频率', freq_headers, freq_rows)
    return lin_freq, orc_freq


def run_feature_ablation_experiment():
    """5.16 特征消融：8维/4维/2维 LinUCB（含合法掩蔽）"""
    print("  特征消融实验...")
    scenarios = [('C=10,ε=1.0', 10, 1.0, 0.8), ('C=100,ε=1.0', 100, 1.0, 0.8), ('非平稳ε', 100, None, 0.8)]
    configs = [('full', 8, '8维完整'), ('medium', 4, '4维简化'), ('minimal', 2, '2维最小')]
    all_results = {}
    for s_name, C, eps_val, alpha_val in scenarios:
        np.random.seed(42)
        qc = np.full(N_ROUNDS, C)
        if eps_val is not None:
            eps = np.full(N_ROUNDS, eps_val)
        else:
            eps = np.ones(N_ROUNDS)
            eps[1000:] = 0.1
        alphas = np.full(N_ROUNDS, alpha_val)
        for f_mode, d, f_name in configs:
            rew, _ = run_linucb_features(qc, eps, alphas, DELTA, N_ROUNDS, N_SEEDS, d, f_mode)
            all_results[(s_name, f_mode)] = rew.sum(axis=1)

    headers = ['场景'] + [f_name for _, _, f_name in configs]
    rows = []
    for s_name, _, _, _ in scenarios:
        row = [s_name]
        for f_mode, _, _ in configs:
            arr = all_results[(s_name, f_mode)]
            row.append(f'{arr.mean():.2f}±{arr.std():.2f}')
        rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '18_feature_ablation.md'),
                  '特征消融实验（LinUCB，8/4/2维特征）', headers, rows)

    fig, ax = plt.subplots(figsize=(12, 7))
    x = np.arange(len(scenarios))
    width = 0.25
    for i, (f_mode, _, f_name) in enumerate(configs):
        means_f = [all_results[(s_name, f_mode)].mean() for s_name, _, _, _ in scenarios]
        stds_f = [all_results[(s_name, f_mode)].std() for s_name, _, _, _ in scenarios]
        ax.bar(x + i * width, means_f, width, label=f_name, alpha=0.85, yerr=stds_f, capsize=3)
    ax.set_xticks(x + width)
    ax.set_xticklabels([s for s, _, _, _ in scenarios])
    ax.set_ylabel('累计奖励 (T=2000)')
    ax.set_title('特征消融实验：LinUCB 在不同特征维度下的性能')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '18_feature_ablation.png'), dpi=200)
    plt.close()


def plot_selection_frequency():
    """机制选择频率：标准场景（C=100, ε=1.0）与强隐私场景（C=1, ε=0.1）"""
    print("  机制选择频率...")
    scenarios = [
        ('标准 (C=100, ε=1.0)', np.full(N_ROUNDS, 100), np.full(N_ROUNDS, 1.0), np.full(N_ROUNDS, 0.8)),
        ('强隐私 (C=1, ε=0.1)', np.full(N_ROUNDS, 1), np.full(N_ROUNDS, 0.1), np.full(N_ROUNDS, 0.8)),
    ]
    freq_data = {}
    for s_name, qc, eps, alphas in scenarios:
        res = run_all_algorithms(qc, eps, alphas, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
        for algo in ['LinUCB', 'DP-BayesTS', 'FixedSkellam', 'Theoretical-Oracle']:
            sel = res[algo + '_sel']
            freq_data[(s_name, algo)] = np.bincount(sel.flatten(), minlength=K) / sel.size

    headers = ['算法'] + [f'{m}(标准)' for m in MECHANISM_NAMES] + [f'{m}(强隐私)' for m in MECHANISM_NAMES]
    rows = []
    for algo in ['LinUCB', 'DP-BayesTS', 'FixedSkellam', 'Theoretical-Oracle']:
        row = [algo]
        for s_name, _, _, _ in scenarios:
            row += [f'{100 * freq_data[(s_name, algo)][i]:.2f}%' for i in range(K)]
        rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '19_selection_frequency.md'),
                  '机制选择频率（标准 vs 强隐私场景）', headers, rows)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, (s_name, _, _, _) in zip(axes, scenarios):
        x = np.arange(K)
        width = 0.25
        for i, algo in enumerate(['LinUCB', 'DP-BayesTS', 'Theoretical-Oracle']):
            ax.bar(x + i * width, [freq_data[(s_name, algo)][j] for j in range(K)],
                   width, label=algo, alpha=0.85)
        ax.set_xticks(x + width)
        ax.set_xticklabels(MECHANISM_NAMES, rotation=20, ha='right', fontsize=9)
        ax.set_ylabel('选择频率')
        ax.set_title(f'机制选择频率：{s_name}')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '19_selection_frequency.png'), dpi=200)
    plt.close()


# ============================================================
#  新增实验：最优机制地图、重置消融、采样开销、δ敏感性
# ============================================================

def run_linucb_with_reset(query_counts, epsilons, alphas, delta, n_rounds, n_seeds=10,
                          alpha_param=1.0, B=None, sigma_est=1.0, ridge_lambda=None):
    """带硬重置的 LinUCB 变体（对照实验）：
    当截断拉普拉斯臂由非法转为合法时，重置该臂的设计矩阵与累积向量。"""
    d = D_CONTEXT
    if ridge_lambda is None:
        ridge_lambda = RIDGE_LAMBDA
    all_rewards = np.zeros((n_seeds, n_rounds))
    all_selections = np.zeros((n_seeds, n_rounds), dtype=int)
    for seed in range(n_seeds):
        np.random.seed(seed + 42)
        scale_est = _make_scale_est(seed)
        normalizer = FeatureNormalizer(d)
        A_inv = [np.eye(d) / (1.0 + ridge_lambda) for _ in range(K)]
        b_vec = [np.zeros(d) for _ in range(K)]
        prev_trlap_legal = None
        for t in range(n_rounds):
            q_t = query_counts[t]
            eps_t = epsilons[t]
            cur_trlap_legal = is_trlap_legal(eps_t, B)
            if prev_trlap_legal is not None and (not prev_trlap_legal) and cur_trlap_legal:
                # 臂 4 由非法转为合法：硬重置
                A_inv[4] = np.eye(d) / (1.0 + ridge_lambda)
                b_vec[4] = np.zeros(d)
            prev_trlap_legal = cur_trlap_legal
            C_est = scale_est.current()
            x_raw = build_context(C_est, eps_t)
            x_t = normalizer.update_and_normalize(x_raw)
            mask = legal_arm_mask(eps_t, B)
            ucb_values = np.full(K, -np.inf)
            for a in range(K):
                if not mask[a]:
                    continue
                theta_hat = A_inv[a] @ b_vec[a]
                exploration = alpha_param * np.sqrt(x_t @ A_inv[a] @ x_t)
                ucb_values[a] = theta_hat @ x_t + exploration
            chosen_arm = int(np.argmax(ucb_values))
            noise = sample_noise(chosen_arm, DELTA_F, eps_t, delta, B, size=1)[0]
            scale_est.update(released_value(q_t, chosen_arm, noise))
            noise_eval = sample_noise(chosen_arm, DELTA_F, eps_t, delta, B, size=1)[0]
            reward = compute_reward(noise_eval, C_est, eps_t, delta, alphas[t], chosen_arm, B)
            A_inv[chosen_arm] = woodbury_update(A_inv[chosen_arm], x_t)
            b_vec[chosen_arm] += reward * x_t
            all_rewards[seed, t] = reward
            all_selections[seed, t] = chosen_arm
    return all_rewards, all_selections


def run_optimal_mechanism_map():
    """最优机制地图：ε×C 网格下理论最优机制（用于展示机制选择的上下文依赖性）"""
    print("  最优机制地图（ε×C）...")
    eps_grid = np.linspace(0.05, 2.5, 50)
    C_grid = np.logspace(0, np.log10(50000), 50)
    alpha_fixed = 0.8
    # 两种口径：(a) 自适应 B=B*（含最优截断参数）；(b) 固定动作空间 B=16（非法时屏蔽）
    opt_adapt = np.zeros((len(eps_grid), len(C_grid)), dtype=int)
    opt_fix = np.zeros((len(eps_grid), len(C_grid)), dtype=int)
    for i, eps_t in enumerate(eps_grid):
        for j, C in enumerate(C_grid):
            denom = max(C + 1, DELTA_F)
            r_adapt = [
                theoretical_reward_v19(a, eps_t, alpha_fixed, denom, DELTA,
                                       max(compute_B_star(eps_t), 0.1) if a == 4 else B_TRUNC)
                for a in range(K)]
            opt_adapt[i, j] = int(np.argmax(r_adapt))
            # 固定 B=16：TrLap 非法时以 -inf 屏蔽
            r_fix = []
            for a in range(K):
                if a == 4 and not is_trlap_legal(eps_t, B_TRUNC):
                    r_fix.append(-np.inf)
                else:
                    r_fix.append(theoretical_reward_v19(a, eps_t, alpha_fixed, denom,
                                                        DELTA, B_TRUNC))
            opt_fix[i, j] = int(np.argmax(r_fix))

    # md 数据文件：固定动作空间（表 23 正文使用）
    headers = ['ε'] + [f'C={C:.0f}' for C in C_grid[::10]]
    rows = []
    for i in range(0, len(eps_grid), 5):
        eps_t = eps_grid[i]
        row = [f'{eps_t:.3f}']
        for j in range(0, len(C_grid), 10):
            row.append(MECHANISM_NAMES[opt_fix[i, j]])
        rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '20_optimal_mechanism_map.md'),
                  '最优机制地图（ε×C，固定动作空间 TrLap B=16；非法时屏蔽）'
                  '——理论最优机制', headers, rows)
    # 自适应 B* 口径的统计（用于正文说明"自适应 TrLap 全域占优"）
    trlap_share = float(np.mean(opt_adapt == 4))
    with io.open(os.path.join(PHOTO_DIR, '20_optimal_mechanism_map.md'), 'a',
                 encoding='utf-8') as f:
        f.write(f'\n\n自适应 B=B* 口径下截断拉普拉斯在 {trlap_share*100:.1f}% 的 '
                f'(ε,C) 网格点上为理论最优；固定 B=16 口径见上表。\n')

    # 机制地图（固定动作空间 / 自适应 B*）——统一出版级样式
    # 色块内直标机制名，不再需要 colorbar；图内不设总标题（题注由正文承担）
    fig, axes = plt.subplots(1, 2, figsize=(20, 7))
    panels = [
        (opt_fix, r'固定动作空间 $B=16$（TrLap 非法时屏蔽）'),
        (opt_adapt, r'自适应 $B=\lceil B^\star\rceil$（含最优截断参数）'),
    ]
    for k, (ax, (idx, ttl)) in enumerate(zip(axes, panels)):
        if _PS_AVAILABLE:
            _PS.draw_mechanism_map(ax, idx)
            _PS.panel_label(ax, 'ab'[k], ttl)
        else:
            cmap = plt.cm.get_cmap('tab10', K)
            im = ax.imshow(idx, origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=K - 1)
            ax.set_xlabel('查询规模 C（对数坐标）')
            ax.set_ylabel('隐私预算 ε')
            ax.set_title(ttl)
    plt.savefig(os.path.join(PHOTO_DIR, '20_optimal_mechanism_map.png'))
    plt.close()
    print(f"  [图表 19] 已保存: 20_optimal_mechanism_map.png（自适应口径 TrLap 占优 {trlap_share*100:.1f}%）")


def run_reset_ablation():
    """重置 vs 不重置消融：ε 在精确合法性界 B* 附近震荡（0.6 与 1.0 交替）"""
    print("  重置消融实验（ε 震荡）...")
    qc = np.full(N_ROUNDS, 100)
    seg = 100
    eps = np.empty(N_ROUNDS)
    for s in range(0, N_ROUNDS, 2 * seg):
        eps[s:s + seg] = 0.6
        eps[s + seg:s + 2 * seg] = 1.0
    alphas = np.full(N_ROUNDS, 0.8)

    rew_noreset, _ = run_linucb(qc, eps, alphas, DELTA, N_ROUNDS, N_SEEDS, B=B_TRUNC, sigma_est=SIGMA_EST)
    rew_reset, _ = run_linucb_with_reset(qc, eps, alphas, DELTA, N_ROUNDS, N_SEEDS, B=B_TRUNC, sigma_est=SIGMA_EST)
    dynt, _ = run_dynamic_trlap(qc, eps, alphas, DELTA, N_ROUNDS, N_SEEDS, B=B_TRUNC)

    totals = {'LinUCB(不重置)': rew_noreset.sum(axis=1),
              'LinUCB(硬重置)': rew_reset.sum(axis=1),
              'Dynamic-TrLap': dynt.sum(axis=1)}

    # 快速震荡（相位 10 轮）：压力测试"学习灾难"
    qc2 = np.full(N_ROUNDS, 100)
    eps2 = np.empty(N_ROUNDS)
    seg2 = 10
    for s2 in range(0, N_ROUNDS, 2 * seg2):
        eps2[s2:s2 + seg2] = 0.6
        eps2[s2 + seg2:s2 + 2 * seg2] = 1.0
    alphas2 = np.full(N_ROUNDS, 0.8)
    rew_nr2, _ = run_linucb(qc2, eps2, alphas2, DELTA, N_ROUNDS, N_SEEDS, B=B_TRUNC, sigma_est=SIGMA_EST)
    rew_r2, _ = run_linucb_with_reset(qc2, eps2, alphas2, DELTA, N_ROUNDS, N_SEEDS, B=B_TRUNC, sigma_est=SIGMA_EST)
    totals2 = {'LinUCB(不重置)': rew_nr2.sum(axis=1),
               'LinUCB(硬重置)': rew_r2.sum(axis=1)}
    headers = ['算法', '累计奖励均值', '标准差']
    rows = [[k, f'{v.mean():.2f}', f'{v.std():.2f}'] for k, v in totals.items()]
    rows += [["--- 快速震荡（相位10轮） ---", "", ""]]
    rows += [[k, f'{v.mean():.2f}', f'{v.std():.2f}'] for k, v in totals2.items()]
    write_data_md(os.path.join(PHOTO_DIR, '21_reset_ablation.md'),
                  '重置vs不重置消融（ε在精确合法性界 B* 附近震荡：相位100轮与相位10轮）',
                  headers, rows)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    x = np.arange(2)
    w = 0.34
    nr = [totals['LinUCB(不重置)'].mean(), totals2['LinUCB(不重置)'].mean()]
    nrs = [totals['LinUCB(不重置)'].std(), totals2['LinUCB(不重置)'].std()]
    hr = [totals['LinUCB(硬重置)'].mean(), totals2['LinUCB(硬重置)'].mean()]
    hrs = [totals['LinUCB(硬重置)'].std(), totals2['LinUCB(硬重置)'].std()]
    b1 = ax.bar(x - w / 2, nr, w, yerr=nrs, capsize=5, color='#E91E63',
                edgecolor='black', alpha=0.85, label='LinUCB（不重置）')
    b2 = ax.bar(x + w / 2, hr, w, yerr=hrs, capsize=5, color='#9E9E9E',
                edgecolor='black', alpha=0.9, label='LinUCB（硬重置）')
    dyn_mean = totals['Dynamic-TrLap'].mean()
    ax.axhline(dyn_mean, color='#795548', ls='--', lw=2,
               label=f'Dynamic-TrLap 参照（{dyn_mean:.2f}）')
    ax.set_xticks(x)
    ax.set_xticklabels(['慢震荡（相位100轮）', '快震荡（相位10轮）'])
    ax.set_ylim(min(nr + hr) - 30, dyn_mean + 30)
    ax.set_ylabel('累计奖励 (T=2000)')
    ax.set_title('重置 vs 不重置消融：ε 在精确合法性界 $B^\\star$ 附近震荡（硬重置略优）')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0,
                f'{b.get_height():.1f}', ha='center', fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '21_reset_ablation.png'), dpi=200)
    plt.close()
    # C4 修复（2026-12-14）：ttest_rel 的**第一个**参数被减第二个，而下方"差值均值"
    # 定义为 d = 硬重置 − 不重置。原顺序 (不重置, 硬重置) 使 t 与差值的符号相反
    # （差值 +7.01 而 t=−12.693），易被误读为"硬重置更差"。改为与差值同向。
    t_reset, p_reset = stats.ttest_rel(totals['LinUCB(硬重置)'], totals['LinUCB(不重置)'])
    t_reset2, p_reset2 = stats.ttest_rel(totals2['LinUCB(硬重置)'], totals2['LinUCB(不重置)'])
    d_slow = totals['LinUCB(硬重置)'] - totals['LinUCB(不重置)']
    d_fast = totals2['LinUCB(硬重置)'] - totals2['LinUCB(不重置)']
    df_slow = len(d_slow) - 1
    df_fast = len(d_fast) - 1
    ci_slow = stats.t.interval(0.95, df_slow, loc=d_slow.mean(), scale=stats.sem(d_slow))
    ci_fast = stats.t.interval(0.95, df_fast, loc=d_fast.mean(), scale=stats.sem(d_fast))
    print(f"    相位100轮 不重置 vs 重置：t={t_reset:.3f}, p={p_reset:.2e}, "
          f"差值均值={d_slow.mean():.2f}, 95%CI=[{ci_slow[0]:.2f}, {ci_slow[1]:.2f}]")
    print(f"    相位10轮  不重置 vs 重置：t={t_reset2:.3f}, p={p_reset2:.2e}, "
          f"差值均值={d_fast.mean():.2f}, 95%CI=[{ci_fast[0]:.2f}, {ci_fast[1]:.2f}]")
    with open(os.path.join(PHOTO_DIR, '21_reset_ablation_stats.md'), 'w', encoding='utf-8') as f:
        f.write('# 重置 vs 不重置消融：独立配对 t 检验\n\n')
        f.write('> 差值统一定义为 $d=\\text{硬重置}-\\text{不重置}$；$H_1$：$d>0$（硬重置更优）。'
                '$t$ 与 $d$ 同号（C4 修复：原表 $t$ 取 (不重置, 硬重置) 顺序，与差值反号）。'
                '标准差为总体标准差（ddof=0）。\n\n')
        f.write('| 场景 | 不重置均值±标准差 | 硬重置均值±标准差 | 差值均值 | 自由度 | t | p | 95% CI |\n')
        f.write('| --- | --- | --- | --- | --- | --- | --- | --- |\n')
        f.write(f'| 慢震荡（相位100轮） | {totals["LinUCB(不重置)"].mean():.2f}±{totals["LinUCB(不重置)"].std():.2f} | '
                f'{totals["LinUCB(硬重置)"].mean():.2f}±{totals["LinUCB(硬重置)"].std():.2f} | '
                f'{d_slow.mean():.2f} | {df_slow} | {t_reset:.3f} | {p_reset:.3e} | '
                f'[{ci_slow[0]:.2f}, {ci_slow[1]:.2f}] |\n')
        f.write(f'| 快震荡（相位10轮） | {totals2["LinUCB(不重置)"].mean():.2f}±{totals2["LinUCB(不重置)"].std():.2f} | '
                f'{totals2["LinUCB(硬重置)"].mean():.2f}±{totals2["LinUCB(硬重置)"].std():.2f} | '
                f'{d_fast.mean():.2f} | {df_fast} | {t_reset2:.3f} | {p_reset2:.3e} | '
                f'[{ci_fast[0]:.2f}, {ci_fast[1]:.2f}] |\n')
    print("  [图表 21] 已保存: 21_reset_ablation.png / 21_reset_ablation_stats.md")


SAMPLING_N_DRAWS = 200000
SAMPLING_N_REPS = 5
SAMPLING_COST_US = None  # 统一采样基准缓存（M7）：dict，见 benchmark_mechanism_sampling


def benchmark_mechanism_sampling(n_draws=SAMPLING_N_DRAWS, n_reps=SAMPLING_N_REPS,
                                 eps_fixed=1.0):
    """机制噪声采样耗时的**唯一**基准（M7 单一口径修复）。

    原项目存在两批互不可比的计时：表 22（5 次重复×200000 次）与表 41
    （单次 50000 次），两者相差近 5 倍，且表 23 的每轮开销也无法由表 41
    直接相加。本函数把协议固定为一处：每机制重复 n_reps 次、每次连续
    n_draws 次 size=1 采样，记该次均值；再报告跨重复的均值与标准差。
    表 22 与表 41 都从本函数（或其落盘结果）派生，保证两表必然自洽。
    """
    global SAMPLING_COST_US
    if SAMPLING_COST_US is not None:
        return SAMPLING_COST_US
    costs = np.zeros((K, n_reps))
    for rep in range(n_reps):
        np.random.seed(42 + rep)
        for a in range(K):
            t0 = time.perf_counter()
            for _ in range(n_draws):
                sample_noise(a, DELTA_F, eps_fixed, DELTA, B_TRUNC, size=1)
            costs[a, rep] = (time.perf_counter() - t0) / n_draws * 1e6
    SAMPLING_COST_US = {
        'costs': costs,
        'means': costs.mean(axis=1),
        'stds': costs.std(axis=1),
        'n_draws': n_draws,
        'n_reps': n_reps,
        'eps': eps_fixed,
    }
    return SAMPLING_COST_US


def run_sampling_cost():
    """各机制噪声采样开销对比（统一协议，见 benchmark_mechanism_sampling）"""
    bench = benchmark_mechanism_sampling()
    costs, means, stds = bench['costs'], bench['means'], bench['stds']
    print(f"  采样开销对比（{bench['n_reps']} 次重复 × {bench['n_draws']} 次，"
          f"ε={bench['eps']}）...")
    ratio_mean = means / means[0]
    ratio_lo = (costs / costs[0]).min(axis=1)
    ratio_hi = (costs / costs[0]).max(axis=1)
    headers = ['机制', '平均采样耗时(µs/次)', '标准差', '相对拉普拉斯倍数(区间)']
    rows = [[MECHANISM_NAMES[i], f'{means[i]:.3f}', f'{stds[i]:.3f}',
             f'[{ratio_lo[i]:.2f}, {ratio_hi[i]:.2f}]'] for i in range(K)]
    write_data_md(os.path.join(PHOTO_DIR, '22_sampling_cost.md'),
                  f'各机制噪声采样开销（µs/次，{bench["n_reps"]}次重复×'
                  f'{bench["n_draws"]}次；ε={bench["eps"]}，B={B_TRUNC}，δ=1e-5）',
                  headers, rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(MECHANISM_NAMES, means, yerr=stds, capsize=4,
           color=MECHANISM_COLORS, edgecolor='black', alpha=0.85)
    ax.set_ylabel('平均采样耗时 (µs/次)')
    ax.set_title('各机制噪声采样开销对比（5 次重复，均值±标准差）')
    ax.grid(axis='y', alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(PHOTO_DIR, '22_sampling_cost.png'), dpi=200)
    plt.close()
    print("  [图表 21] 已保存: 21_sampling_cost.png")
    print("  Skellam/拉普拉斯 倍数区间: [%.2f, %.2f]" % (ratio_lo[3], ratio_hi[3]))


def run_delta_sensitivity():
    """δ 敏感性：δ∈{1e-6,1e-5,1e-4} 下计数查询 C=100 的关键算法性能"""
    print("  δ 敏感性实验...")
    deltas = [1e-6, 1e-5, 1e-4]
    qc = np.full(N_ROUNDS, 100)
    eps = np.full(N_ROUNDS, 1.0)
    alphas = np.full(N_ROUNDS, 0.8)
    algos = ALGO_LABELS
    res = {a: np.zeros(len(deltas)) for a in algos}
    res_std = {a: np.zeros(len(deltas)) for a in algos}
    for di, dlt in enumerate(deltas):
        rr = run_all_algorithms(qc, eps, alphas, dlt, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
        for a in algos:
            arr = rr[a].sum(axis=1)
            res[a][di] = arr.mean()
            res_std[a][di] = arr.std()
    headers = ['算法'] + [f'δ={d:.0e}' for d in deltas]
    rows = []
    for a in algos:
        row = [a]
        for di in range(len(deltas)):
            row.append(f'{res[a][di]:.2f}±{res_std[a][di]:.2f}')
        rows.append(row)
    write_data_md(os.path.join(PHOTO_DIR, '16_delta_sensitivity.md'),
                  'δ敏感性实验（C=100, ε=1.0）', headers, rows)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors_map = dict(zip(ALGO_LABELS, ALGO_COLORS))
    for a in algos:
        ax.errorbar([str(d) for d in deltas], res[a], yerr=res_std[a], label=a,
                    color=colors_map[a], marker='o', capsize=4, linewidth=2)
    ax.set_xlabel('松弛参数 δ')
    ax.set_ylabel('累计奖励 (T=2000)')
    ax.set_title('δ 敏感性：计数查询 C=100, ε=1.0')
    ax.grid(alpha=0.3)
    # [v10] 15 条曲线横贯全宽，轴内图例必然压线；移至图底（ncol=8 → 2 行）
    if _PS_AVAILABLE:
        _PS.legend_below_fig(fig, *ax.get_legend_handles_labels(), ncol=8, dy=0.012)
    else:
        _h, _l = ax.get_legend_handles_labels()
        fig.legend(_h, _l, loc='lower center', ncol=8, frameon=False,
                   bbox_to_anchor=(0.5, 0.012))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    plt.savefig(os.path.join(PHOTO_DIR, '16_delta_sensitivity.png'))
    plt.close()
    print("  [图表 22] 已保存: 22_delta_sensitivity.png")
def quick_verify_oracle():
    """
    快速验证Oracle修复：在多个场景下检查Oracle是否显著优于Random。
    返回True表示验证通过。
    """
    print("\n" + "=" * 70)
    print("快速验证 Oracle...")
    print("=" * 70)

    test_scenarios = [
        ('平稳 C=100, ε=1.0', generate_stationary_scenario(N_ROUNDS, C_fixed=100, eps_fixed=1.0)),
        ('平稳 C=10, ε=1.0', generate_stationary_scenario(N_ROUNDS, C_fixed=10, eps_fixed=1.0)),
        ('非平稳 ε突变', generate_nonstationary_eps_scenario(N_ROUNDS)),
        ('动态α反转', generate_dynamic_alpha_scenario(N_ROUNDS)),
    ]

    all_passed = True
    for name, (qc, eps, alphas_arr) in test_scenarios:
        if DEBUG_ORACLE:
            debug_oracle_detailed(qc, eps, alphas_arr, DELTA, N_ROUNDS, B_TRUNC, label=name)

        # 运行Oracle和Random
        oracle_rew, _ = run_theoretical_oracle(qc, eps, alphas_arr, DELTA, N_ROUNDS, n_seeds=2, B=B_TRUNC)
        random_rew, _ = run_random(qc, eps, alphas_arr, DELTA, N_ROUNDS, n_seeds=2, B=B_TRUNC)

        oracle_mean = oracle_rew.sum(axis=1).mean()
        random_mean = random_rew.sum(axis=1).mean()
        ratio = oracle_mean / random_mean if random_mean > 0 else float('inf')

        status = "✓ 通过" if ratio > 1.05 else "✗ 失败"
        if ratio <= 1.05:
            all_passed = False

        print(f"  {name:25s}: Oracle={oracle_mean:.2f}, Random={random_mean:.2f}, "
              f"比值={ratio:.3f} {status}")

    print()
    return all_passed


# ============================================================
# 主函数（: 13个实验场景）
# ============================================================

def run_het_misspec_experiment():
    """异质机制误设实验（A1）：
    (a) Skellam λ 实际 = 10×理论（ε=0.1, C=1）：理论查表策略按误标 λ 决策而受损，
        学习类算法通过评估样本观测实际噪声后恢复；
    (b) 截断拉普拉斯实际通信 = 24 比特（ε=1.0, C=100）：理论侧仍相信 6 比特。"""
    print("  异质误设(a)：Skellam λ 实际=10×理论（ε=0.1, C=1）...")
    global SKELLAM_MULT
    qc = np.full(N_ROUNDS, 1)
    eps = np.full(N_ROUNDS, 0.1)
    al = np.full(N_ROUNDS, 0.8)
    SKELLAM_MULT = 10.0
    res_a = run_all_algorithms(qc, eps, al, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
    SKELLAM_MULT = 1.0
    names = ALGO_LABELS
    means = {n: res_a[n].sum(axis=1).mean() for n in names}
    stds = {n: res_a[n].sum(axis=1).std() for n in names}
    headers = ['算法', '累计奖励均值', '标准差']
    rows = [[n, f'{means[n]:.2f}', f'{stds[n]:.2f}'] for n in names]
    write_data_md(os.path.join(PHOTO_DIR, '25_het_misspec_skellam.md'),
                  '异质机制误设(a)：Skellam λ 实际=10×理论（ε=0.1, C=1）累计奖励对比', headers, rows)
    print("    已保存 25_het_misspec_skellam.md")

    print("  异质误设(b)：TrLap 实际通信=24 比特（ε=1.0, C=100）...")
    global ACTUAL_TRLAP_COMM
    qc2, eps2, al2 = generate_stationary_scenario(N_ROUNDS, C_fixed=100)
    ACTUAL_TRLAP_COMM = 24
    res_b = run_all_algorithms(qc2, eps2, al2, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
    ACTUAL_TRLAP_COMM = None
    means = {n: res_b[n].sum(axis=1).mean() for n in names}
    stds = {n: res_b[n].sum(axis=1).std() for n in names}
    rows = [[n, f'{means[n]:.2f}', f'{stds[n]:.2f}'] for n in names]
    write_data_md(os.path.join(PHOTO_DIR, '26_het_misspec_comm.md'),
                  '异质机制误设(b)：截断拉普拉斯实际通信=24 比特（ε=1.0, C=100）累计奖励对比', headers, rows)
    print("    已保存 26_het_misspec_comm.md")


def run_explore_decomposition():
    """探索成本分解（A6-3）：LinUCB 与 Dynamic-TrLap 在 C=100 平稳场景的分段平均奖励"""
    print("  探索成本分解（C=100 平稳）...")
    qc, eps, al = generate_stationary_scenario(N_ROUNDS, C_fixed=100)
    lu, _ = run_linucb(qc, eps, al, DELTA, N_ROUNDS, n_seeds=N_SEEDS,
                       alpha_param=ALPHA_PARAM_LIN, B=B_TRUNC, sigma_est=SIGMA_EST)
    dy, _ = run_dynamic_trlap(qc, eps, al, DELTA, N_ROUNDS, n_seeds=N_SEEDS, B=B_TRUNC)
    segments = [(1, 200, '第 1—200 轮'), (201, 1000, '第 201—1000 轮'), (1001, 2000, '第 1001—2000 轮')]
    headers = ['轮次段', 'LinUCB 平均奖励', 'Dynamic-TrLap 平均奖励', '差距（Dyn−LinUCB）']
    rows = []
    for lo, hi, name in segments:
        lm = lu[:, lo - 1:hi].mean()
        dm = dy[:, lo - 1:hi].mean()
        rows.append([name, f'{lm:.4f}', f'{dm:.4f}', f'{dm - lm:.4f}'])
    write_data_md(os.path.join(PHOTO_DIR, '27_explore_decomp.md'),
                  f'探索成本分解：C=100 平稳场景分段平均奖励（{N_SEEDS} seeds）', headers, rows)
    print("    已保存 27_explore_decomp.md")


def run_lints_ucb_scans():
    """LinTS 温度 v 与 UCB 系数 c 的调参扫描（A6-2）"""
    print("  LinTS v / UCB c 调参扫描（C=100 平稳）...")
    qc, eps, al = generate_stationary_scenario(N_ROUNDS, C_fixed=100)
    rows_v = []
    for v_ in [0.5, 1.0, 2.0]:
        rew, _ = run_lints(qc, eps, al, DELTA, N_ROUNDS, n_seeds=N_SEEDS, v=v_, B=B_TRUNC, sigma_est=SIGMA_EST)
        rows_v.append([f'v={v_}', f'{rew.sum(axis=1).mean():.2f}', f'{rew.sum(axis=1).std():.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '15_hp_lints_v.md'),
                  '超参数敏感性：LinTS 温度 v 扫描（C=100, ε=1.0）',
                  ['参数', 'LinTS 累计奖励', '标准差'], rows_v)
    rows_c = []
    for c_ in [0.5, 1.0, 2.0]:
        rew, _ = run_ucb(qc, eps, al, DELTA, N_ROUNDS, n_seeds=N_SEEDS, B=B_TRUNC, c_ucb=c_)
        rows_c.append([f'c={c_}', f'{rew.sum(axis=1).mean():.2f}', f'{rew.sum(axis=1).std():.2f}'])
    write_data_md(os.path.join(PHOTO_DIR, '15_hp_ucb_c.md'),
                  '超参数敏感性：UCB 系数 c 扫描（C=100, ε=1.0）',
                  ['参数', 'UCB 累计奖励', '标准差'], rows_c)
    print("    已保存 15_hp_lints_v.md / 15_hp_ucb_c.md")


def benchmark_system_overhead():
    """系统完整链路分段计时基准（A7）：上下文 / 臂选择 / 采样+奖励 / 模型更新 各段每轮耗时"""
    print("  系统开销分段基准（LinUCB，C=100 平稳场景）...")
    qc, eps, alphas_arr = generate_stationary_scenario(N_ROUNDS, C_fixed=100)
    sampler = _make_sampler(None)
    delta = DELTA
    d = D_CONTEXT
    repeats = 5
    seg = np.zeros((repeats, 4))
    for rep_i in range(repeats):
        for seed in range(1):
            np.random.seed(seed + 42)
            scale_est = _make_scale_est(seed)
            normalizer = FeatureNormalizer(d)
            A_inv = [np.eye(d) / (1.0 + RIDGE_LAMBDA) for _ in range(K)]
            b_vec = [np.zeros(d) for _ in range(K)]
            t_ctx = t_smp = t_upd = 0.0
            for t in range(N_ROUNDS):
                q_t = qc[t]
                eps_t = eps[t]
                t0 = time.perf_counter()
                C_est = scale_est.current()
                x_raw = build_context(C_est, eps_t)
                x_t = normalizer.update_and_normalize(x_raw)
                mask = legal_arm_mask(eps_t, B_TRUNC)
                ucb_values = np.full(K, -np.inf)
                for a in range(K):
                    if not mask[a]:
                        continue
                    theta_hat = A_inv[a] @ b_vec[a]
                    exploration = ALPHA_PARAM_LIN * np.sqrt(x_t @ A_inv[a] @ x_t)
                    ucb_values[a] = theta_hat @ x_t + exploration
                chosen_arm = int(np.argmax(ucb_values))
                t1 = time.perf_counter()
                noise = sampler(chosen_arm, DELTA_F, eps_t, delta, B_TRUNC, 1)[0]
                scale_est.update(released_value(q_t, chosen_arm, noise))
                noise_eval = sampler(chosen_arm, DELTA_F, eps_t, delta, B_TRUNC, 1)[0]
                reward = compute_reward(noise_eval, C_est, eps_t, delta, alphas_arr[t], chosen_arm, B_TRUNC)
                t2 = time.perf_counter()
                A_inv[chosen_arm] = woodbury_update(A_inv[chosen_arm], x_t)
                b_vec[chosen_arm] += reward * x_t
                t3 = time.perf_counter()
                t_ctx += t1 - t0
                t_smp += t2 - t1
                t_upd += t3 - t2
            # 段1 = 上下文+选择，段2 = 采样+奖励，段3 = 更新
            seg[rep_i, 0] = t_ctx / N_ROUNDS * 1e6
            seg[rep_i, 1] = t_smp / N_ROUNDS * 1e6
            seg[rep_i, 2] = t_upd / N_ROUNDS * 1e6
            seg[rep_i, 3] = (t_ctx + t_smp + t_upd) / N_ROUNDS * 1e6
    mean_seg = seg.mean(axis=0)
    std_seg = seg.std(axis=0)
    headers = ['分段', '平均耗时（µs/轮）', '标准差（µs/轮）']
    rows = [
        ['上下文构建+标准化+臂选择', f'{mean_seg[0]:.1f}', f'{std_seg[0]:.1f}'],
        ['机制采样×2 + 奖励计算', f'{mean_seg[1]:.1f}', f'{std_seg[1]:.1f}'],
        ['模型更新（Woodbury）', f'{mean_seg[2]:.1f}', f'{std_seg[2]:.1f}'],
        ['每轮合计', f'{mean_seg[3]:.1f}', f'{std_seg[3]:.1f}'],
    ]
    write_data_md(os.path.join(PHOTO_DIR, '23_system_overhead.md'),
                  '系统开销分段基准：LinUCB 每轮各段耗时（µs/轮，5 次重复）', headers, rows)
    print(f"    每轮合计 {mean_seg[3]:.1f} µs（上下文+选择 {mean_seg[0]:.1f} / 采样+奖励 {mean_seg[1]:.1f} / 更新 {mean_seg[2]:.1f}）")


def run_s7_alpha05_export():
    """S7（α=0.5）场景数据导出（表12 数据来源，v4 重新生成）"""
    print("  S7（α=0.5）场景导出...")
    qc, eps, al = generate_alpha_half_scenario(N_ROUNDS, C_fixed=100, eps_fixed=1.0)
    res = run_all_algorithms(qc, eps, al, DELTA, N_ROUNDS, N_SEEDS, B_TRUNC, SIGMA_EST)
    headers = ['算法', '累计奖励均值', '标准差']
    rows = []
    for n in ['LinUCB', 'MapLookup', 'Continuous-Oracle']:
        rows.append([n, f'{res[n].sum(axis=1).mean():.2f}', f'{res[n].sum(axis=1).std():.2f}'])
    ratio = res['LinUCB'].sum(axis=1).mean() / res['Continuous-Oracle'].sum(axis=1).mean() * 100
    rows.append(['LinUCB/Continuous-Oracle', f'{ratio:.2f}%', '—'])
    write_data_md(os.path.join(PHOTO_DIR, '24_s7_alpha05.md'),
                  'S7（α=0.5）场景补充数据：LinUCB / MapLookup / Continuous-Oracle（表12 数据来源）',
                  headers, rows)
    print("    已保存 24_s7_alpha05.md")


def export_hyperparameter_summary():
    """为 15_hyperparameter_sensitivity.png 生成同名汇总数据文件（项目规则：每图配同名 md）"""
    print("  超参数敏感性汇总数据...")
    files = ['15_hp_alpha.md', '15_hp_ridge.md', '15_hp_sw_window.md']
    parts = ['# 超参数敏感性汇总数据（对应 15_hyperparameter_sensitivity.png）\n']
    for fn in files:
        fp = os.path.join(PHOTO_DIR, fn)
        if os.path.exists(fp):
            parts.append('## ' + fn + '\n')
            parts.append(Path(fp).read_text(encoding='utf-8'))
            parts.append('\n')
    Path(os.path.join(PHOTO_DIR, '15_hyperparameter_sensitivity.md')).write_text(
        '\n'.join(parts), encoding='utf-8')
    print("    已保存 15_hyperparameter_sensitivity.md")


def main():
    """主执行函数"""
    start_time = time.time()
    print("=" * 70)
    print("  v4 仿真脚本：自适应差分隐私噪声机制选择")
    print("  核心：评估样本奖励（选择状态数据无关）+ 合法性边界B_min + 15算法基线 + 精确Oracle")
    print("=" * 70)
    print(f"  参数：T={N_ROUNDS}, Seeds={N_SEEDS}, K={K}, d={D_CONTEXT}")
    print(f"  Δf={DELTA_F}, δ={DELTA}, B={B_TRUNC}, Ridge λ={RIDGE_LAMBDA}")
    print(f"  算法数：{len(ALGO_LABELS)}（含Continuous-Oracle和Theoretical-Oracle）")
    print(f"  输出目录: {PHOTO_DIR}")
    print()

    print("[1/26] 生成方差对比图..."); plot_variance_comparison()
    print("\n[2/26] 生成Skellam λ对比图..."); plot_skellam_lambda_comparison()
    print("\n[3/26] 生成计数查询场景图..."); plot_count_query_scenario()
    print("\n[4/26] 生成均值查询场景图..."); plot_mean_query_scenario()
    print("\n[5/26] 生成非平稳ε突变场景图..."); plot_nonstationary_eps_scenario()
    print("\n[6/26] 生成动态α反转场景图..."); plot_dynamic_alpha_scenario()
    print("\n[7/26] 生成Adult数据集场景图..."); plot_adult_scenario()
    print("\n[8/26] 生成复合非平稳场景图..."); plot_composite_nonstationary_scenario()
    print("\n[9/26] 生成多真实数据集对比图..."); plot_multi_real_dataset_scenario()
    print("\n[10/26] 生成综合性能对比图..."); plot_comprehensive_comparison()
    print("\n[11/26] 生成模型误设场景图..."); plot_model_misspecification_scenario()
    print("\n[12/26] 生成模型误设非平稳场景图..."); plot_model_misspecification_nonstationary_scenario()
    print("\n[13/26] 生成累积遗憾分析图..."); plot_cumulative_regret_analysis()
    print("\n[14/26] 生成梯度误设实验图..."); plot_gradient_misspecification_experiment()
    print("\n[15/26] 生成超参数敏感性实验图..."); plot_hyperparameter_sensitivity()
    print("\n[16/26] 生成强隐私小查询场景（ε=0.1, C=1）..."); run_strong_privacy_experiment()
    print("\n[17/26] 生成特征消融实验..."); run_feature_ablation_experiment()
    print("\n[18/26] 生成机制选择频率图..."); plot_selection_frequency()
    print("\n[19/26] 生成最优机制地图..."); run_optimal_mechanism_map()
    print("\n[20/26] 生成重置消融实验..."); run_reset_ablation()
    print("\n[21/26] 生成采样开销对比..."); run_sampling_cost()
    print("\n[22/26] 生成δ敏感性实验..."); run_delta_sensitivity()
    print("\n[23/26] 生成系统开销分段基准..."); benchmark_system_overhead()
    print("\n[24/26] 异质机制误设实验..."); run_het_misspec_experiment()
    print("\n[25/26] 探索成本分解..."); run_explore_decomposition()
    print("\n[26/26] LinTS/UCB 调参扫描..."); run_lints_ucb_scans()
    # M2 修复：表 24（S7 α=0.5）原先只有函数、没有调用点，tables/ 里始终缺这一张表。
    print("\n[附加] S7（α=0.5）场景数据导出（表 24 数据来源）..."); run_s7_alpha05_export()
    # M2 修复（二处）：超参数敏感性汇总表（对应 15_hyperparameter_sensitivity.png）
    # 同样只有函数 export_hyperparameter_summary、没有调用点，tables/ 缺这张表，
    # 而 results/tables 里有（当年手工跑过一次）。补上调用点，使"每图配同名 md"的规则自动成立。
    print("\n[附加] 超参数敏感性汇总表（对应图 15）..."); export_hyperparameter_summary()

    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"  全部完成！总耗时: {elapsed/60:.1f} 分钟")
    print(f"  结果保存在: {PHOTO_DIR}")
    print(f"{'='*70}")

if __name__ == '__main__':
    # 先用快速验证检查Oracle修复
    print("开始快速验证...")
    passed = quick_verify_oracle()
    if passed:
        print("✓ Oracle验证通过！Oracle显著优于Random。")
        print("  开始完整仿真...\n")
        main()
    else:
        print("✗ Oracle验证失败！启用详细调试模式重新运行...")
        DEBUG_ORACLE = True
        quick_verify_oracle()
        print("\n  详细调试信息已打印，请检查上方输出。")
        print("  仍然继续运行完整仿真...\n")
        main()
