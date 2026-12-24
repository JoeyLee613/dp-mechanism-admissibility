# -*- coding: utf-8 -*-
"""M5：命题 5（截断拉普拉斯复合奖励在 B=B* 处最大）的独立验证脚本。

原项目只有代码路径与数值，没有任何独立验证。本脚本用三条互不依赖的路径核验：

  [A] 符号证明（sympy，精确）
      命题 4：E[e^{-|z|/s}] = (s/(s+b)) · (1 - e^{-B/b}e^{-B/s}) / (1 - e^{-B/b})
      作替换 u = e^{-B/b} ∈ (0,1)，p = 1 + b/s > 1，得 g(u) = (1-u^p)/(1-u)。
      g'(u) 的分子化为 N(u) = 1 - p·u^{p-1} + (p-1)·u^p。
      N'(u) = p(p-1)u^{p-2}(u-1) < 0（0<u<1），且 N(1)=0 ⇒ N(u)>0 ⇒ g'(u)>0。
      而 u 关于 B 严格递减 ⇒ 期望效用关于 B **严格递减**。
      通信奖励 = 1 - ⌈log2(2B+1)⌉/32 关于 B **单调不增**。
      故复合奖励 α·util + (1-α)·comm 在合法集 {B : B ≥ B*} 上取最大于最小合法 B。
  [B] 命题 4 公式的蒙特卡洛核对（与命题本身无关的独立路径）
  [C] 数值网格：对每个 (ε, s, α)，在整数 B 上全扫描，确认真实 argmax = ⌈B*⌉

另量化「B=⌈B*⌉ 相对固定 B=16 的增益」，这解释了 Continuous-Oracle 为何采用自适应截断。

输出：tables/48_prop5_verification.md
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: F401  （仅保持与原脚本一致的绘图后端，不产图）
import numpy as np
import sympy as sp

sys.stdout.reconfigure(encoding='utf-8')

import simulation as v

ROOT = os.path.dirname(os.path.abspath(__file__))
PHOTO = os.path.join(os.path.dirname(ROOT), 'results', 'tables')
EPS_GRID = (0.05, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5)
S_GRID = (2, 11, 101, 1001, 5001)      # s = C+1，对应 C = 1 / 10 / 100 / 1000 / 5000
ALPHA_GRID = (0.0, 0.5, 0.8, 1.0)
COMM_MAX = 32.0
DELTA_F = 1.0


# ----------------------------------------------------------------------
# [A] 符号证明
# ----------------------------------------------------------------------
def symbolic_proof():
    u, p = sp.symbols('u p', positive=True)
    P = sp.symbols('P', positive=True)  # 用 P 代替 p 以保证指数可处理
    g = (1 - u ** P) / (1 - u)
    dg = sp.simplify(sp.diff(g, u))
    # dg 的分母 (1-u)^2 > 0；取分子并化到标准形
    num = sp.simplify(sp.together(dg).as_numer_denom()[0])
    # 期望标准形：1 - P·u^{P-1} + (P-1)·u^P
    target = 1 - P * u ** (P - 1) + (P - 1) * u ** P
    # sympy 的 together() 保留了一个公共因子 u（因 u>0 可安全约去），
    # 实际得到 dg/du = u·N(u) / [u·(1-u)^2]，故先约去 u 再比较。
    num_u = sp.simplify(num / u)
    num_ok = sp.simplify(num_u - target) == 0
    den_u = sp.simplify(sp.together(dg).as_numer_denom()[1] / u)
    den_ok = sp.simplify(den_u - (1 - u) ** 2) == 0

    # N'(u) = P(P-1)u^{P-2}(u-1) < 0 于 (0,1)
    dN = sp.simplify(sp.diff(target, u))
    dN_target = P * (P - 1) * u ** (P - 2) * (u - 1)
    dN_ok = sp.simplify(sp.expand(dN - dN_target)) == 0
    # N(1) = 0
    N1 = sp.simplify(target.subs(u, 1))
    N1_ok = (N1 == 0)
    # 注：N(0)=1 只在 P 远离 1 时成立（P→1 时 u^{P-1}→1 极慢），
    # 而证明链不需要 N(0)——只需"N 严格递减 + N(1)=0"即可得 N(u)>0 on (0,1)。

    # 数值抽样复核（浮点下 u→1 处 g 平坦、P 大时 u^{P-2} 下溢，
    # 故只作为辅助复核，用相对容差而非严格符号判定）
    rng = np.random.RandomState(0)
    uu = rng.uniform(1e-9, 1 - 1e-9, 200000)
    pp = rng.uniform(1.0001, 500.0, 200000)
    with np.errstate(under='ignore', invalid='ignore'):
        NN = 1 - pp * uu ** (pp - 1) + (pp - 1) * uu ** pp
    numeric_min = float(np.nanmin(NN))
    numeric_ok = numeric_min > -1e-9

    return {
        'num_ok': bool(num_ok),
        'den_ok': bool(den_ok),
        'dN_ok': bool(dN_ok),
        'N1_ok': bool(N1_ok),
        'numeric_min_N': numeric_min,
        'numeric_ok': bool(numeric_ok),
        'dg_expr': str(dg),
        'num_standard': '1 - P*u**(P-1) + (P-1)*u**P',
    }


# ----------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------
def util_formula(eps, s, B, delta_f=DELTA_F):
    """命题 4（与 simulation.theoretical_util_reward_v19 同式，独立重写一份）"""
    b = delta_f / eps
    if B <= 0:
        return 1.0
    x = B / b
    if x >= 700:
        return s / (s + b)
    denom = s + b
    return (s / denom) * (1.0 - np.exp(-x - B / s)) / (1.0 - np.exp(-x))


def comm_bits(B):
    """稳定取标量比特数。

    `simulation.get_comm_bits` 对**数组**输入返回 list（批量口径），传
    numpy 整数时也会走批量分支，此时 `list / float` 直接 TypeError。

    **C3 修复（2026-12-14）**：返回的是五机制的比特列表
    `[拉普拉斯 32, 高斯 32, 离散高斯 16, Skellam 16, 截断拉普拉斯 ⌈log2(2B+1)⌉]`，
    本命题只关心**截断拉普拉斯**，必须取下标 **4**；此前误取下标 0（拉普拉斯恒为
    32），导致表 48 [D] 的"通信比特"列 18 行全部为 32.0，通信项被常数化，
    `+0.00%` 增益并非真实口径下的结果。
    """
    r = v.get_comm_bits(1.0, v.DELTA, int(B))
    if isinstance(r, (list, tuple, np.ndarray)):
        r = r[4]
    return float(r)


def composite(eps, s, B, alpha, delta_f=DELTA_F):
    if alpha <= 0.0:
        return 1.0 - comm_bits(B) / COMM_MAX
    ru = util_formula(eps, s, B, delta_f)
    if alpha >= 1.0:
        return ru
    rc = 1.0 - comm_bits(B) / COMM_MAX
    return alpha * ru + (1 - alpha) * rc


# ----------------------------------------------------------------------
# [B] 命题 4 的蒙特卡洛核对
# ----------------------------------------------------------------------
def mc_check(eps, s, B, n=400000, seed=7):
    np.random.seed(seed)
    z = v.sample_truncated_laplace(DELTA_F, eps, B, size=n)
    mc = float(np.mean(np.exp(-np.abs(z) / s)))
    # 同一实现下 sim 的理论式
    sim = float(v.theoretical_util_reward_v19(4, eps, s, v.DELTA, B))
    return mc, sim, util_formula(eps, s, B)


# ----------------------------------------------------------------------
# [C] 整数 B 全扫描，确认真实 argmax
# ----------------------------------------------------------------------
def grid_argmax_check(eps, s, alpha, span=400):
    b_star = float(v.compute_B_star(eps))
    lo = int(np.ceil(b_star))
    Bs = np.arange(lo, lo + span + 1)
    vals = np.array([composite(eps, s, B, alpha) for B in Bs])
    amax = int(Bs[int(np.argmax(vals))])
    # 检查严格单调（在 util 权重 >0 时）
    diffs = np.diff(vals)
    mono = bool(np.all(diffs <= 1e-12))
    return b_star, lo, amax, mono, vals


def main():
    print('=' * 74)
    print('  M5 命题 5 独立验证：截断拉普拉斯复合奖励在 B=B* 处最大')
    print('=' * 74)

    lines = []
    ok_all = True

    # ---- [A] 符号 ----
    print('\n[A] 符号证明 ...')
    sym = symbolic_proof()
    print(f"    分母 = (1-u)^2: {sym['den_ok']}")
    print(f"    分子标准形匹配: {sym['num_ok']}")
    print(f"    N'(u) 匹配 P(P-1)u^(P-2)(u-1): {sym['dN_ok']}")
    print(f"    N(1)=0: {sym['N1_ok']}")
    print(f"    数值抽样 min N(u) = {sym['numeric_min_N']:.3e}（辅助复核，容差 -1e-9）")
    sym_pass = (sym['den_ok'] and sym['num_ok'] and sym['dN_ok']
                and sym['N1_ok'] and sym['numeric_ok'])
    ok_all &= sym_pass
    lines.append('## [A] 符号证明\n')
    lines.append('命题 4 的期望效用 '
                 + r'$E[e^{-|z|/s}]=\frac{s}{s+b}\cdot'
                 + r'\frac{1-e^{-B/b}e^{-B/s}}{1-e^{-B/b}}$'
                 + r' 中令 $u=e^{-B/b}\in(0,1)$、$P=1+b/s>1$，得 '
                 + r'$g(u)=\frac{1-u^P}{1-u}$（整体乘以常因子 $1/P$）。' + '\n')
    lines.append(r'求导：$\frac{dg}{du}=\frac{N(u)}{u\,(1-u)^2}$，'
                 r'其中 $N(u)=1-Pu^{P-1}+(P-1)u^P$'
                 r'（sympy 的 `together` 会保留公共因子 $u$，约去后即为标准形）。' + '\n')
    lines.append(r'再求导：$N\'(u)=P(P-1)\,u^{P-2}\,(u-1)$。'
                 r'因 $P>1$ 且 $0<u<1$，故 $N\'(u)<0$，即 $N$ 在 $(0,1)$ 上**严格递减**；'
                 r'又 $N(1)=0$，故对一切 $u\in(0,1)$ 有 $N(u)>0$。' + '\n')
    lines.append(r'分母 $u(1-u)^2>0$，于是 $g\'(u)>0$，$g$ 在 $(0,1)$ 上严格递增。' + '\n')
    lines.append(r'而 $u=e^{-B/b}$ 关于 $B$ **严格递减**，故**期望效用关于 $B$ 严格递减**；'
                 '通信奖励 $1-\\lceil\\log_2(2B+1)\\rceil/32$ 关于 $B$ 单调不增。\n')
    lines.append('复合奖励两项均不增 ⇒ 在合法集 $\\{B:B\\ge B^\\star\\}$ 上取最大于**最小合法**'
                 '$B=\\lceil B^\\star\\rceil$。命题 5 成立。\n')
    tbl = [('$\\frac{dg}{du}$ 分母约去公共因子 $u$ 后 $=(1-u)^2>0$',
            '是' if sym['den_ok'] else '**否**'),
           ('sympy 化到标准形 $N(u)$', '是' if sym['num_ok'] else '**否**'),
           ("$N'(u)=P(P-1)u^{P-2}(u-1)<0$", '是' if sym['dN_ok'] else '**否**'),
           ('$N(1)=0$（配合严格递减 ⇒ $N(u)>0$）', '是' if sym['N1_ok'] else '**否**'),
           ('数值抽样 20 万点 $\\min N(u)$（辅助）',
            f"{sym['numeric_min_N']:.3e}" + ('' if sym['numeric_ok'] else '（数值零）'))]
    lines.append('| 检查项 | 结果 |')
    lines.append('| --- | --- |')
    for a, b_ in tbl:
        lines.append(f'| {a} | {b_} |')
    lines.append('')

    # ---- [B] 命题4 MC ----
    print('\n[B] 命题 4 公式 vs 蒙特卡洛 ...')
    mc_rows = []
    mc_ok = True
    for eps in (0.1, 1.0, 2.5):
        b_star = float(v.compute_B_star(eps))
        for k in (1.0, 3.0, 30.0):
            B = int(np.ceil(b_star * k))
            s = 101
            mc, v6v, own = mc_check(eps, s, B)
            rel = abs(own - mc) / max(mc, 1e-12)
            good = rel < 3e-3
            mc_ok &= good
            mc_rows.append((eps, B, s, mc, own, v6v, rel, good))
            print(f"    ε={eps:>4}, B={B:>6}, s={s}: MC={mc:.6f} 公式={own:.6f} "
                  f"相对差={rel:.2e} {'OK' if good else 'FAIL'}")
    ok_all &= mc_ok
    lines.append('## [B] 命题 4 公式的蒙特卡洛核对\n')
    lines.append('40 万次截断拉普拉斯采样、$\\Delta f=1$、$s=101$；'
                 '"公式"列用本脚本独立重写的命题 4 表达式，'
                 '"sim 实现"列用 `theoretical_util_reward_v19`。\n')
    lines.append('| $\\varepsilon$ | $B$ | 蒙特卡洛 | 公式 | sim 实现 | 相对差 | 判定 |')
    lines.append('| --- | --- | --- | --- | --- | --- | --- |')
    for eps, B, s, mc, own, v6v, rel, good in mc_rows:
        lines.append(f'| {eps} | {B} | {mc:.6f} | {own:.6f} | {v6v:.6f} | '
                     f'{rel:.2e} | {"一致" if good else "**不一致**"} |')
    lines.append('')

    # ---- [C] 整数 B 全扫描 ----
    print('\n[C] 整数 B 全扫描（argmax 是否 = ceil(B*)）...')
    scan_rows = []
    arg_ok = True
    mono_ok = True
    for eps in EPS_GRID:
        b_star = float(v.compute_B_star(eps))
        lo = int(np.ceil(b_star))
        for alpha in ALPHA_GRID:
            for s in S_GRID:
                b_star_i, lo_i, amax, mono, vals = grid_argmax_check(eps, s, alpha)
                same = (amax == lo_i)
                arg_ok &= same
                mono_ok &= mono
                scan_rows.append((eps, b_star_i, lo_i, s, alpha, amax, mono, same))
    print(f'    共 {len(scan_rows)} 组 (ε, s, α)：argmax==⌈B*⌉ 全部成立 = {arg_ok}；'
          f'复合奖励在整数 B 上单调不增 = {mono_ok}')
    ok_all &= arg_ok and mono_ok
    lines.append('## [C] 数值网格：真实 argmax 是否 = $\\lceil B^\\star\\rceil$\n')
    lines.append(f'$\\varepsilon\\in${{{", ".join(str(x) for x in EPS_GRID)}}}，'
                 f'$s=C+1\\in${{{", ".join(str(x) for x in S_GRID)}}}，'
                 f'$\\alpha\\in${{{", ".join(str(x) for x in ALPHA_GRID)}}}，'
                 f'整数 $B$ 从 $\\lceil B^\\star\\rceil$ 起扫描 400 个点。\n')
    lines.append(f'共 {len(scan_rows)} 组：**argmax 全部等于 $\\lceil B^\\star\\rceil$：'
                 f'{"是" if arg_ok else "否"}**；'
                 f'复合奖励在整数 $B$ 上单调不增：{"是" if mono_ok else "否"}。\n')

    # ---- [D] B* 相对固定 B=16 的增益 ----
    print('\n[D] B=ceil(B*) 相对固定 B=16 的增益 ...')
    gain_rows = []
    for eps in EPS_GRID:
        b_star = float(v.compute_B_star(eps))
        lo = int(np.ceil(b_star))
        for s in (2, 101):
            u_star = util_formula(eps, s, lo)
            u_fix = util_formula(eps, s, 16)
            c_star = comm_bits(lo)
            # 固定 B=16 在 eps<0.7675 时非法，此时无对照
            legal = (16 >= b_star)
            r_star = 0.8 * u_star + 0.2 * (1 - c_star / COMM_MAX)
            if legal:
                r_fix = 0.8 * u_fix + 0.2 * (1 - comm_bits(16) / COMM_MAX)
                gain = (r_star - r_fix) / r_fix * 100
            else:
                r_fix, gain = float('nan'), float('nan')
            gain_rows.append((eps, b_star, lo, c_star, s, u_star, u_fix,
                              r_star, r_fix, gain, legal))
            print(f"    ε={eps:>4}: B*={b_star:>9.3f} ⌈B*⌉={lo:>5} ({c_star:>2} bit), "
                  f"s={s:>4}: util*={u_star:.6f} vs util(16)={u_fix:.6f}"
                  + (f", 复合增益={gain:+.2f}%" if legal else ', B=16 非法'))

    lines.append('## [D] 自适应截断 $B=\\lceil B^\\star\\rceil$ 相对固定 $B=16$ 的增益\n')
    lines.append('$\\alpha=0.8$、$\\Delta f=1$、$\\delta=10^{-5}$。'
                 '$B=16$ 仅在 $\\varepsilon\\gtrsim0.7675$ 时合法，更小的 $\\varepsilon$ 无对照。\n')
    lines.append('| $\\varepsilon$ | $B^\\star$ | $\\lceil B^\\star\\rceil$ | 通信比特 | '
                 '$s$ | util($B^\\star$) | util(16) | 复合($B^\\star$) | 复合(16) | 增益 |')
    lines.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for (eps, b_star, lo, c_star, s, u_star, u_fix,
         r_star, r_fix, gain, legal) in gain_rows:
        gtxt = f'{gain:+.2f}%' if legal else '—（B=16 非法）'
        rftxt = f'{r_fix:.6f}' if legal else '—'
        lines.append(f'| {eps} | {b_star:.4f} | {lo} | {c_star} | {s} | '
                     f'{u_star:.6f} | {u_fix:.6f} | {r_star:.6f} | {rftxt} | {gtxt} |')
    lines.append('')

    # ---- 结论 ----
    lines.append('## 结论\n')
    lines.append(f'三条路径（符号证明 / 蒙特卡洛 / 整数网格全扫描）'
                 f'**{"全部通过" if ok_all else "存在未通过项"}**。'
                 '命题 5 成立，且最优截断参数就是最小的合法整数截断 '
                 '$B=\\lceil B^\\star\\rceil$；这与 `Continuous-Oracle` 的取法一致。')
    lines.append('')
    lines.append('注意两个口径细节（勿混用）：'
                 '① 本命题在**固定 $B=16$ 动作空间**下不适用——那套地图里'
                 '截断拉普拉斯在 $\\varepsilon<0.7675$ 时被掩码屏蔽（见表 20 与 L2）；'
                 '② $B^\\star$ 是实数下界，实际可用整数取 $\\lceil B^\\star\\rceil$，'
                 '此时通信比特 $\\lceil\\log_2(2B+1)\\rceil$ 与 $B_{\\min}$ 口径相同（命题 1 的零通信代价）。')

    os.makedirs(PHOTO, exist_ok=True)
    out = os.path.join(PHOTO, '48_prop5_verification.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('# 表48 命题 5 独立验证：截断拉普拉斯复合奖励在 $B=B^\\star$ 处最大\n\n')
        f.write('\n'.join(lines) + '\n')
    print(f'\n已保存 {out}')
    print(f'总体判定: {"通过" if ok_all else "未通过"}')
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
