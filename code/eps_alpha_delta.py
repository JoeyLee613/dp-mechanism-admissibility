# -*- coding: utf-8 -*-
"""补 G9（ε×α 联合扫描）与 G11（δ 在 ε=0.3 下的敏感性）。

覆盖矩阵 §三 指出的两个空白：
- **G9**：α 扫描只在 ε=1.0、C=100、且只对 LinUCB 做过一次（表 15_hp_alpha）；
  ε 与 α 从未联合扫描（S6 只反转 α，未同时改 ε）。故无法判断"最优 α 是否随 ε 漂移"。
- **G11**：δ 只 3 档且都在 ε=1.0（表 16）。L1 声明"改变 δ_max 需重算"，而表 30 显示
  $B_{\min}$ 相对 $B^\star$ 的保守幅度随 ε 减小而增大 ⇒ δ 的交互在小 ε 处最强，却从未测过。

本脚本对每个格子跑**完整 15 算法**（与主实验同口径：T=2000、ddof=0、seed+42），
因此结果可直接与表 03/12 的行名对齐，也可单独当"该 (ε,α,δ) 下的排行榜"用。

网格：
  G9 : ε ∈ {0.5, 1.0} × α ∈ {0.5, 0.8, 1.0}   （C=100，δ=1e-5）      6 格
  G11: ε = 0.3，δ ∈ {1e-6, 1e-4}               （C=100，α=0.8）      2 格（δ=1e-5 参考格复用 G9 不适用，另跑）

用法：
    python eps_alpha_delta.py            # 两个都跑
    python eps_alpha_delta.py g9
    python eps_alpha_delta.py g11
    python eps_alpha_delta.py --seeds 3  # 速测
输出：
    supplementary_tables/supp_ε与α联合扫描.md
    supplementary_tables/supp_δ敏感性_小ε.md
    supplementary_tables/_eps_alpha_delta.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import simulation as v

OUT_NAME = 'supplementary_tables'
C_FIXED = 100.0

G9_EPS = [0.5, 1.0]
G9_ALPHA = [0.5, 0.8, 1.0]
G11_EPS = 0.3
G11_DELTAS = [1e-6, 1e-5, 1e-4]


def _run(eps, alpha, delta, n_seeds, tag=''):
    qc = np.full(v.N_ROUNDS, C_FIXED)
    ep = np.full(v.N_ROUNDS, eps)
    al = np.full(v.N_ROUNDS, alpha)
    t0 = time.time()
    res = v.run_all_algorithms(qc, ep, al, delta, v.N_ROUNDS, n_seeds, v.B_TRUNC)
    cell = {}
    for name in v.ALGO_LABELS:
        s = res[name].sum(axis=1)
        cell[name] = (float(s.mean()), float(s.std()))
    arms = [int(x) for x in v.legal_arm_mask(eps, v.B_TRUNC)]
    print(f'  {tag} ε={eps} α={alpha} δ={delta:g}: 最优 '
          f'{max(cell, key=lambda k: cell[k][0])} '
          f'({max(cell.values(), key=lambda x: x[0])[0]:.2f})  '
          f'合法臂 {sum(arms)}/5  ({time.time()-t0:.0f}s)', flush=True)
    return cell, arms


def _table(cells, order, label_key):
    L = []
    names = v.ALGO_LABELS
    L.append('| 算法 | ' + ' | '.join(order) + ' |')
    L.append('| --- | ' + ' | '.join(['---'] * len(order)) + ' |')
    for nm in names:
        cells_row = []
        for o in order:
            m, s = cells[o][nm]
            cells_row.append(f'{m:.2f}±{s:.2f}')
        L.append(f'| {nm} | ' + ' | '.join(cells_row) + ' |')
    return L


def main(argv):
    do = [x for x in ('g9', 'g11') if x in argv] or ['g9', 'g11']
    n_seeds = v.N_SEEDS
    if '--seeds' in argv:
        n_seeds = int(argv[argv.index('--seeds') + 1])

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(v.__file__))), 'results', OUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    print(f'[v31] 输出 {out_dir}  seeds={n_seeds}  T={v.N_ROUNDS}  C={C_FIXED:g}', flush=True)
    payload = {'n_seeds': n_seeds, 'T': v.N_ROUNDS, 'C': C_FIXED}
    t_all = time.time()

    if 'g9' in do:
        print('\n[v31] === G9 ε × α 联合扫描 ===', flush=True)
        cells, arms = {}, {}
        for eps in G9_EPS:
            for alpha in G9_ALPHA:
                k = f'ε{eps:g}_α{alpha:g}'
                cells[k], arms[k] = _run(eps, alpha, v.DELTA, n_seeds, 'G9')
        payload['g9'] = {'cells': cells, 'legal_arms': arms,
                         'eps': G9_EPS, 'alpha': G9_ALPHA}

        order = [f'ε{e:g}_α{a:g}' for e in G9_EPS for a in G9_ALPHA]
        L = []
        L.append('# 补充表：ε × α 联合扫描（C=100，完整 15 算法）\n')
        L.append(f'**补 G9**：此前 α 扫描只在 ε=1.0、C=100、仅 LinUCB（表 15_hp_alpha），'
                 f'ε 与 α 从未联合扫描。本表为 {len(order)} 格 × 15 算法 × {n_seeds} seeds × '
                 f'T={v.N_ROUNDS}，口径与主实验一致（ddof=0、seed+42）。\n')
        L.append(f'$C={C_FIXED:g}$、$\\delta=10^{{-5}}$、$\\Delta f=1$、$B=16$。\n')
        L.append('## 1 累计奖励（均值±总体标准差）\n')
        L += _table(cells, order, 'εα')
        L.append('')
        L.append('## 2 各格最优与关键对比\n')
        L.append('| 格 | 最优算法 | 最优奖励 | MapLookup | Dynamic-TrLap | LinUCB | 合法臂 |')
        L.append('| --- | --- | --- | --- | --- | --- | --- |')
        for k in order:
            c = cells[k]
            best = max(c, key=lambda nm: c[nm][0])
            L.append(f'| {k} | {best} | {c[best][0]:.2f} | {c["MapLookup"][0]:.2f} | '
                     f'{c["Dynamic-TrLap"][0]:.2f} | {c["LinUCB"][0]:.2f} | '
                     f'{sum(arms[k])}/5 |')
        L.append('')

        # 关键读数：α 的最优值是否随 ε 漂移
        L.append('## 3 判读\n')
        for eps in G9_EPS:
            ks = [f'ε{eps:g}_α{a:g}' for a in G9_ALPHA]
            lin = [cells[k]['LinUCB'][0] for k in ks]
            ml = [cells[k]['MapLookup'][0] for k in ks]
            L.append(f'- **ε={eps:g}**：LinUCB 在 α={"/".join(str(a) for a in G9_ALPHA)} 上为 '
                     f'{" / ".join(f"{x:.2f}" for x in lin)}（最优 α={G9_ALPHA[int(np.argmax(lin))]}）；'
                     f'MapLookup 为 {" / ".join(f"{x:.2f}" for x in ml)}。')
        L.append('')
        L.append(f'（注：$\\alpha$ 同时出现在**奖励定义**里——$r_t=\\alpha r^{{util}}+(1-\\alpha)r^{{comm}}$，'
                 f'所以跨 α 比较"累计奖励"比的是**同一个指标在不同目标函数下的实现**，'
                 f'不能读成"α 越大越好"。正确读法是：在给定 α 下谁更接近该 α 的 Continuous-Oracle。'
                 f'本表未列出各 α 的 Oracle 值，引用时须与 `Continuous-Oracle` 行相减后再比。）')
        p = os.path.join(out_dir, 'supp_ε与α联合扫描.md')
        with open(p, 'w', encoding='utf-8') as f:
            f.write('\n'.join(L) + '\n')
        print(f'  写出 {os.path.basename(p)}', flush=True)

    if 'g11' in do:
        print('\n[v31] === G11 δ 敏感性（ε=0.3）===', flush=True)
        cells, arms = {}, {}
        for dl in G11_DELTAS:
            k = f'δ{dl:g}'
            cells[k], arms[k] = _run(G11_EPS, 0.8, dl, n_seeds, 'G11')
        payload['g11'] = {'cells': cells, 'legal_arms': arms,
                          'eps': G11_EPS, 'deltas': G11_DELTAS}

        order = [f'δ{d:g}' for d in G11_DELTAS]
        L = []
        L.append('# 补充表：$\\delta$ 敏感性在 $\\varepsilon=0.3$（小 ε 处）\n')
        L.append(f'**补 G11**：主实验的 $\\delta$ 敏感性（表 16）只覆盖 $\\varepsilon=1.0$ 三档。'
                 f'但表 30 显示 $B_{{\\min}}$ 相对 $B^\\star$ 的保守幅度**随 ε 减小而增大**'
                 f'（ε=0.05 时 47.3%，ε=1.0 时 10.1%），故 δ 的交互在小 ε 处最强。'
                 f'本表在 $\\varepsilon={G11_EPS}$ 上补 {len(G11_DELTAS)} 档 δ。\n')
        L.append(f'$C={C_FIXED:g}$、$\\alpha=0.8$、$B=16$、{n_seeds} seeds、$T={v.N_ROUNDS}$。\n')
        L.append('## 1 累计奖励（均值±总体标准差）\n')
        L += _table(cells, order, 'δ')
        L.append('')
        L.append('## 2 合法臂与机制参量随 δ 的变化\n')
        L.append('| δ | 合法臂数 | $B^\\star$ | $\\lceil B^\\star\\rceil$ | $\\sigma_G$ | $\\lambda^\\star$ |')
        L.append('| --- | --- | --- | --- | --- | --- |')
        for dl in G11_DELTAS:
            k = f'δ{dl:g}'
            # 注意：`simulation.compute_B_star(epsilon)` 只接受 1 个参数（内部用常量
            # `DELTA=1e-5`），因此这里按命题 1′ 的闭式直接按任意 δ 算：
            #   B* = (Δf/ε)·ln((e^ε − 1 + 2δ)/(2δ))
            bs = (v.DELTA_F if hasattr(v, 'DELTA_F') else 1.0) / G11_EPS * \
                 float(np.log((np.exp(G11_EPS) - 1.0 + 2.0 * dl) / (2.0 * dl)))
            try:
                sg = float(v.calibrate_gaussian_sigma(G11_EPS, dl))
            except Exception:
                sg = float('nan')
            try:
                lam = float(v.get_correct_skellam_lambda(G11_EPS, dl))
            except Exception:
                lam = float('nan')
            L.append(f'| {dl:g} | {sum(arms[k])}/5 | {bs:.4f} | {int(np.ceil(bs))} | '
                     f'{sg:.6f} | {lam:.6f} |')
        L.append('')
        L.append('## 3 判读要点\n')
        L.append('1. $B^\\star$ 与 $\\sigma_G$ 都**线性依赖** $\\ln(1/\\delta)$，所以 δ 从 '
                 '$10^{-6}$ 放到 $10^{-4}$（差 2 个数量级）时截断拉普拉斯的合法支撑与'
                 '高斯噪声尺度都会系统变化——这直接影响"B=16 是否合法"与合法臂计数。')
        L.append('2. 若某档 δ 下合法臂数变化，则该档的**动作空间**与其他档不同，'
                 '算法间比较不能跨档合并。')
        L.append('3. 本表只补了 $\\varepsilon=0.3$；$\\varepsilon\\lesssim0.1$ 处的 δ 交互更强'
                 '（保守幅度 >30%），但那时 B=16 早已非法、主实验的动作空间解释不同，故未继续下探。')
        p = os.path.join(out_dir, 'supp_δ敏感性_小ε.md')
        with open(p, 'w', encoding='utf-8') as f:
            f.write('\n'.join(L) + '\n')
        print(f'  写出 {os.path.basename(p)}', flush=True)

    js = os.path.join(out_dir, '_eps_alpha_delta.json')
    with open(js, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f'[v31] 完成，用时 {time.time()-t_all:.1f} s，写出 {os.path.basename(js)}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
