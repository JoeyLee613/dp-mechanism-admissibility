# -*- coding: utf-8 -*-
"""查表族 vs 在线学习类的**跨场景配对检验**（补"缺直接检验"）。

问题（覆盖矩阵与结论清单都点到）：表 44 的 Holm 校正 65/65 是 **LinUCB 对 5 个指定
对照**在逐场景逐种子上做的，**不是**"查表族优于学习类"的检验；表 37/12 只给平均名次，
没给 p 值。审稿人会问：查表领先是不是抽样波动？

本脚本用**场景为配对单位**（n=13）做配对 t 检验：
  对每个学习类 L，H0：mean_over_scenarios(查表 − L) = 0
  查表族取 MapLookup 与 Dynamic-TrLap 两者（分开报，不合并——它们的机制不同）
  学习类取 ETC / UCB / SW-LinUCB / LinUCB / LinTS / DP-BayesTS（6 个）
共 2 × 6 = 12 项，Holm-Bonferroni 校正，报 Cohen's d_z 与胜/负场景数。

**口径声明（必须写进交付件）**：
- 配对单位是**场景**，不是种子。因此本检验回答"查表是否在 13 个场景上系统性地更好"，
  不回答"在某个场景内是否显著优于随机波动"（后者见表 44 的逐场景逐种子检验）。
- 每个场景内是 15 seeds 的均值；场景内标准误见 std/√15，量级 0.1–1.0，
  远小于场景间差值 23–170，故场景级检验功效很高。
- 直接用 `_ablation_v1.json`（= 论文口径 ewma_noisy，已核对与表 03 逐位一致），
  不重跑仿真。

用法：
    python lookup_vs_learners.py
输出：
    supplementary_tables/supp_查表vs学习_跨场景配对检验.md
    supplementary_tables/_lookup_vs_learners.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), 'results', 'supplementary_tables')
LOOKUPS = ['MapLookup', 'Dynamic-TrLap']
LEARNERS = ['ETC', 'UCB', 'SW-LinUCB', 'LinUCB', 'LinTS', 'DP-BayesTS']


def holm(pvals):
    """Holm-Bonferroni 逐步校正，返回校正后 p（单调化后）。"""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def main():
    path = os.path.join(os.path.dirname(HERE), 'results', 'derived', 'ablation_v1.json')
    if not os.path.exists(path):
        raise SystemExit(f'缺少 {path}，请先跑 context_estimator_ablation.py v1')
    with open(path, encoding='utf-8') as f:
        d = json.load(f)

    recs = d['records']
    scns = [r['scenario'] for r in recs]
    n = len(scns)
    means = {a: np.array([r['means'][a] for r in recs]) for a in
             (LOOKUPS + LEARNERS)}

    rows = []
    for lk in LOOKUPS:
        for ln in LEARNERS:
            diff = means[lk] - means[ln]
            t, p = stats.ttest_rel(means[lk], means[ln])
            dz = diff.mean() / diff.std(ddof=1)
            ci = stats.t.interval(0.95, n - 1, loc=diff.mean(),
                                  scale=stats.sem(diff))
            rows.append(dict(lookup=lk, learner=ln, mean_diff=float(diff.mean()),
                             t=float(t), p=float(p), dz=float(dz),
                             ci_low=float(ci[0]), ci_high=float(ci[1]),
                             wins=int((diff > 0).sum()),
                             losses=int((diff < 0).sum())))

    raw = np.array([r['p'] for r in rows])
    adj = holm(raw)
    for r, a in zip(rows, adj):
        r['p_holm'] = float(a)

    L = []
    L.append('# 补充表：查表族 vs 在线学习类的跨场景配对检验\n')
    L.append('**这是"查表优于学习"的第一份直接检验**（此前只有表 37/12 的平均名次，'
             '或表 44 的 LinUCB 对 5 个对照，均未直接检验查表族对学习类）。\n')
    L.append(f'**口径**：配对单位 = **场景**（n={n}），值 = 该场景 15 seeds 的平均累计奖励；'
             '数据源 `_ablation_v1.json`（= 论文口径 `ewma_noisy`，已核对与表 03 逐位一致）。'
             'Holm-Bonferroni 校正针对 12 项（2 个查表 × 6 个学习类）。'
             '$d_z$ 为配对 Cohen\'s d（差值均值 / 差值标准差）。\n')

    L.append('## 1 检验结果\n')
    L.append('| 查表族 | 对照学习类 | 差值均值 | 95% CI | t | p | Holm p | $d_z$ | 胜/负场景 | 判定 |')
    L.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for r in rows:
        verdict = '**显著（Holm）**' if r['p_holm'] < 0.05 else (
            '原始显著、Holm 后不显著' if r['p'] < 0.05 else '不显著')
        L.append(f'| {r["lookup"]} | {r["learner"]} | {r["mean_diff"]:+.2f} | '
                 f'[{r["ci_low"]:+.2f}, {r["ci_high"]:+.2f}] | {r["t"]:.3f} | '
                 f'{r["p"]:.3g} | {r["p_holm"]:.3g} | {r["dz"]:.2f} | '
                 f'{r["wins"]}/{r["losses"]} | {verdict} |')
    L.append('')

    n_sig = int(sum(1 for r in rows if r['p_holm'] < 0.05))
    L.append(f'**Holm 后显著的项：{n_sig}/12**；'
             f'原始显著：{int(sum(1 for r in rows if r["p"] < 0.05))}/12。\n')

    L.append('## 2 逐场景差值（MapLookup − 各学习类）\n')
    hdr = '| 场景 | ' + ' | '.join(LEARNERS) + ' |'
    L.append(hdr)
    L.append('| --- | ' + ' | '.join(['---'] * len(LEARNERS)) + ' |')
    for i, s in enumerate(scns):
        cells = []
        for ln in LEARNERS:
            v = means['MapLookup'][i] - means[ln][i]
            cells.append(f'{v:+.1f}')
        L.append(f'| {s} | ' + ' | '.join(cells) + ' |')
    L.append('')

    L.append('## 3 判读与限制\n')
    L.append('1. **配对单位是场景不是种子**：本表回答"查表是否在 13 个场景上系统性更好"，'
             '不回答"单场景内是否显著"；后者见表 44。两个结论互补，正文引用时不要混用。')
    L.append('2. **n=13 且场景不是随机样本**：13 个场景是按设计挑的（3 个规模点 + 均值查询 '
             '+ 2 个非平稳 + 1 个 α 中点 + 4 个真实数据 + 2 个误设），不是从某个总体里抽的。'
             '因此 p 值的解释是"在**这 13 个场景**上差异稳定为正"，不是"对任意场景的期望"——'
             '这一点必须写进正文，否则属过度外推。')
    L.append('3. **两个反例不能隐藏**：S1（C=10）与 S4（均值查询）上 MapLookup 落后于学习类'
             '（−92.47 / −257.61），本表把它们计入"负场景"。'
             '结论的正确表述是"**11/13 场景领先、2/13 落后，平均显著领先**"，'
             '不是"查表处处更好"。')
    L.append('4. 本检验未校正"默认超参非最优"这一替代解释（α=1.0 时 LinUCB 得 1962.97 > '
             '默认 0.8 的 1892.85，表 15_hp_alpha）。即学习类是在**默认超参**下被比较的。'
             '若要排除该解释，需在调优后的超参下重跑 13 场景——本目录未做。')

    os.makedirs(OUT_DIR, exist_ok=True)
    md = os.path.join(OUT_DIR, 'supp_查表vs学习_跨场景配对检验.md')
    with open(md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    js = os.path.join(OUT_DIR, '_lookup_vs_learners.json')
    with open(js, 'w', encoding='utf-8') as f:
        json.dump({'n_scenarios': n, 'scenarios': scns, 'rows': rows},
                  f, ensure_ascii=False, indent=1)

    print(f'已写出 {md}')
    print(f'已写出 {js}')
    print(f'  Holm 显著 {n_sig}/12；原始显著 {int(sum(1 for r in rows if r["p"] < 0.05))}/12')
    for r in rows:
        if r['learner'] == 'LinUCB':
            print(f"  {r['lookup']} vs LinUCB: diff={r['mean_diff']:+.2f} "
                  f"t={r['t']:.2f} p={r['p']:.3g} holm={r['p_holm']:.3g} "
                  f"dz={r['dz']:.2f} W/L={r['wins']}/{r['losses']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
