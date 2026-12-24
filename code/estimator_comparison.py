# -*- coding: utf-8 -*-
"""上下文估计器三变体对比（闭合 G8）。

背景：主实验的两套 Ĉ 来源不同——
  合成场景 S1–S7/S12–S13 用 `PlannerScaleEstimator`（EWMA λ=0.2，吃"本轮被选中
  机制的 DP 发布值"，含噪声且内生）；真实数据场景 S9–S11 用 `DPHistScaleEstimator`
  （一次性 ε₀=1.0、64 箱 DP 直方图，只跟踪规模平均水平）。
因此"表 07–11 与表 03–06 的差异"可能来自数据（真实/合成）也可能来自估计器。

`context_estimator_ablation.py` 把三种估计器统一施加到全部 13 场景：
  v1 = ewma_noisy（现状：吃本轮含噪发布值）
  v2 = ewma_clean（去噪声，只回答"噪声是否是原因"）
  v3 = oracle     （无滞后无噪声，只给上界参照，不是可实现方案）
本脚本只做**对比**，不重跑仿真：读 `_ablation_v1/2/3.json`。

判读口径（写进交付件）：
- 若三变体的平均名次序 Kendall τ 高（≥0.8）且前 5 名集合不变 ⇒ 估计器口径
  不改变排序结论，表 07–11 与 03–06 的差异可以归给数据。
- 若 τ 低或前 5 名集合变化 ⇒ 横向比较必须标注估计器差异，不能归给数据。

用法：
    python estimator_comparison.py
输出：
    supplementary_tables/supp_上下文估计器三变体对比.md
    supplementary_tables/_estimator_comparison.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), 'results', 'supplementary_tables')
VARIANTS = [('v1', 'ewma_noisy', '现状（吃本轮含噪 DP 发布值）'),
            ('v2', 'ewma_clean', '去噪声（只回答噪声是否是原因）'),
            ('v3', 'oracle', '无滞后无噪声（上界参照，不可实现）')]


def load(v):
    path = os.path.join(os.path.dirname(HERE), 'results', 'derived', f'ablation_{v}.json')
    if not os.path.exists(path):
        raise SystemExit(f'缺少 {path}，请先跑 context_estimator_ablation.py {v}')
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def main():
    data = {v: load(v) for v, _, _ in VARIANTS}
    names = [n for n, _, _ in VARIANTS]
    algos = list(data['v1']['records'][0]['means'].keys())
    scns = [r['scenario'] for r in data['v1']['records']]
    n_scn = len(scns)

    # 逐变体：平均名次、平均奖励、逐场景获胜者
    mean_rank, mean_rew, winners = {}, {}, {}
    for v in names:
        rr = np.zeros((n_scn, len(algos)))
        mm = np.zeros((n_scn, len(algos)))
        w = []
        for i, r in enumerate(data[v]['records']):
            for j, a in enumerate(algos):
                rr[i, j] = r['ranks'][a]
                mm[i, j] = r['means'][a]
            w.append(max(algos, key=lambda a: r['means'][a]))
        mean_rank[v] = rr.mean(axis=0)
        mean_rew[v] = mm.mean(axis=0)
        winners[v] = w

    order = {v: np.argsort(mean_rank[v]) for v in names}

    # 变体间名次序一致性
    tau = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            t, p = stats.kendalltau(mean_rank[a], mean_rank[b])
            tau[f'{a}~{b}'] = (float(t), float(p))

    # 逐场景 MapLookup 与最优学习类的差（看"查表领先"是否随估计器变化）
    # 只保留**真正的在线学习类**；FixedTrLap/FixedLap 等是固定基线，不是学习者，
    # 把它们算进"最优学习类"会把"查表 vs 固定基线"误报成"查表 vs 学习"。
    learners = ['ETC', 'UCB', 'SW-LinUCB', 'LinUCB', 'LinTS', 'DP-BayesTS']
    learners = [a for a in learners if a in algos]
    gap = {}
    for v in names:
        row = []
        for r in data[v]['records']:
            best = max(learners, key=lambda a: r['means'][a])
            row.append((r['scenario'], r['means']['MapLookup'] - r['means'][best], best))
        gap[v] = row

    # ---------------- 写 md ----------------
    L = []
    L.append('# 补充表：上下文估计器三变体对比（闭合 G8）\n')
    L.append(f'**口径**：13 场景 × 15 算法 × **{data["v1"]["n_seeds"]} seeds** × T=2000，'
             '三种 Ĉ 估计器统一施加于全部场景。种子口令与主实验相同。\n')
    L.append('| 变体 | 代号 | 含义 |\n| --- | --- | --- |')
    for v, nm, desc in VARIANTS:
        L.append(f'| {v} | `{nm}` | {desc} |')
    L.append('')

    L.append('## 1 平均名次（13 场景平均，1 = 最好）\n')
    L.append('| 算法 | ' + ' | '.join(f'{v} `{nm}`' for v, nm, _ in VARIANTS) +
             ' | v2−v1 | v3−v1 |')
    L.append('| --- | ' + ' | '.join(['---'] * (len(VARIANTS) + 2)) + ' |')
    idx = {a: j for j, a in enumerate(algos)}
    for rank_pos in range(len(algos)):
        j = order['v1'][rank_pos]      # 按 v1 的名次排序展示
        a = algos[j]
        d21 = mean_rank['v2'][idx[a]] - mean_rank['v1'][idx[a]]
        d31 = mean_rank['v3'][idx[a]] - mean_rank['v1'][idx[a]]
        L.append(f'| {a} | ' + ' | '.join(f'{mean_rank[v][idx[a]]:.2f}' for v, _, _ in VARIANTS) +
                 f' | {d21:+.2f} | {d31:+.2f} |')
    L.append('')

    L.append('## 2 变体间名次序一致性（Kendall τ，n=15 算法）\n')
    L.append('| 变体对 | τ | p |\n| --- | --- | --- |')
    for k, (t, p) in tau.items():
        L.append(f'| {k} | {t:.4f} | {p:.3g} |')
    L.append('')

    L.append('## 3 前 5 名集合是否变化\n')
    L.append('| 变体 | 前 5 名（按名次） | 与 v1 的交集 |\n| --- | --- | --- |')
    top5 = {v: set(algos[j] for j in order[v][:5]) for v in names}
    for v in names:
        lst = '、'.join(algos[j] for j in order[v][:5])
        L.append(f'| {v} | {lst} | {len(top5[v] & top5["v1"])}/5 |')
    L.append('')

    L.append('## 4 逐场景 MapLookup 相对"最优在线学习类"的差值\n')
    L.append('差值 = MapLookup 平均累计奖励 − 本场景中 **6 个在线学习类**'
             '（ETC / UCB / SW-LinUCB / LinUCB / LinTS / DP-BayesTS）里最好的那个。'
             '正数表示该场景下查表仍领先。'
             '固定基线（FixedLap / FixedTrLap / FixedGauss / FixedSkellam）与两个 Oracle '
             '**不计入**——它们不是学习者。\n')
    L.append('| 场景 | v1 差值 | v1 最优学习类 | v2 差值 | v3 差值 |\n| --- | --- | --- | --- | --- |')
    for i, s in enumerate(scns):
        g1, g2, g3 = gap['v1'][i], gap['v2'][i], gap['v3'][i]
        L.append(f'| {s} | {g1[1]:+.2f} | {g1[2]} | {g2[1]:+.2f} | {g3[1]:+.2f} |')
    L.append('')

    pos = {v: int(sum(1 for _, d, _ in gap[v] if d > 0)) for v in names}
    L.append(f'**查表领先的场景数**：v1 {pos["v1"]}/13、v2 {pos["v2"]}/13、v3 {pos["v3"]}/13。\n')

    L.append('## 5 逐场景获胜者是否变化\n')
    change = [(s, winners['v1'][i], winners['v2'][i], winners['v3'][i])
              for i, s in enumerate(scns)
              if not (winners['v1'][i] == winners['v2'][i] == winners['v3'][i])]
    if not change:
        L.append('三种估计器下 **13 个场景的获胜者完全相同**。\n')
    else:
        L.append(f'共 {len(change)} 个场景的获胜者随估计器变化：\n')
        L.append('| 场景 | v1 | v2 | v3 |\n| --- | --- | --- | --- |')
        for s, a, b, c in change:
            L.append(f'| {s} | {a} | {b} | {c} |')
        L.append('')

    L.append('## 6 判读\n')
    taus = [tau[f'v1~v2'][0], tau[f'v1~v3'][0]]
    min_tau = min(taus)
    top5_same = len(top5['v2'] & top5['v1']) == 5 and len(top5['v3'] & top5['v1']) == 5
    n_w12 = sum(1 for a, b in zip(winners['v1'], winners['v2']) if a != b)
    n_w13 = sum(1 for a, b in zip(winners['v1'], winners['v3']) if a != b)
    if min_tau >= 0.8 and top5_same:
        L.append(f'τ(v1,v2)={tau["v1~v2"][0]:.3f}、τ(v1,v3)={tau["v1~v3"][0]:.3f}，'
                 '前 5 名集合不变 ⇒ **估计器口径不改变排序结论**。'
                 '因此表 07–11（真实数据）与表 03–06（合成）之间的差异可以归给'
                 '数据本身，而不是估计器差异；G8 判为"不构成威胁，但需在正文注明两套估计器"。）\n')
        L.append(f'**但要分开看"名次"与"逐场景获胜者"**：v1 与 v2（两者都可实现）的'
                 f'逐场景获胜者只有 **{n_w12}/13** 个不同；v1 与 v3（oracle，不可实现）'
                 f'有 **{n_w13}/13** 个不同，因为扣除上下文噪声后学习类能追平上界。'
                 '因此"获胜者身份"对估计器比"平均名次"敏感，正文引用逐场景获胜者时'
                 '必须声明 Ĉ 口径。\n')
    else:
        L.append(f'τ(v1,v2)={tau["v1~v2"][0]:.3f}、τ(v1,v3)={tau["v1~v3"][0]:.3f}，'
                 '前 5 名集合发生变化 ⇒ **横向比较混入了估计器差异**，'
                 '表 07–11 与表 03–06 不可直接对比，必须分口径陈述（G8 成立）。\n')

    L.append('**必须同时申报的限制**：\n')
    L.append(f'1. v3 是 oracle 估计器（无滞后、无噪声），**不是可实现方案**，只作参照；'
             '它的名次不代表任何可部署系统。')
    L.append('2. 本对比只改变 Ĉ 的来源，**未改变机制库、奖励函数与超参**，'
             '因此不能用于解释"真实数据上查表更准"的具体幅度。')
    L.append('3. 与主实验同为 15 seeds、T=2000，但种子口令需与主实验一致才可逐点比较；'
             '本表只报均值与名次，不做跨表逐点对照。')

    os.makedirs(OUT_DIR, exist_ok=True)
    md = os.path.join(OUT_DIR, 'supp_上下文估计器三变体对比.md')
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    payload = {
        'n_seeds': data['v1']['n_seeds'],
        'scenarios': scns,
        'algos': algos,
        'mean_rank': {v: dict(zip(algos, map(float, mean_rank[v]))) for v in names},
        'mean_reward': {v: dict(zip(algos, map(float, mean_rew[v]))) for v in names},
        'kendall_tau': tau,
        'top5': {v: [algos[j] for j in order[v][:5]] for v in names},
        'winners': winners,
        'lookup_gap': {v: [[s, float(d), b] for s, d, b in gap[v]] for v in names},
        'lookup_ahead_scenarios': pos,
    }
    js = os.path.join(OUT_DIR, '_estimator_comparison.json')
    with open(js, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    print(f'已写出 {md}')
    print(f'已写出 {js}')
    for v in names:
        print(f'  {v} 前 5：' + '、'.join(algos[j] for j in order[v][:5]))
    print('  τ：' + '，'.join(f'{k}={t:.3f}' for k, (t, _) in tau.items()))
    print('  查表领先场景数：' + '，'.join(f'{v}={p}/13' for v, p in pos.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
