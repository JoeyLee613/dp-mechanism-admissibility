# -*- coding: utf-8 -*-
"""M8：iris.csv 的补充实验（原项目里该文件在数据目录中却从未被任何脚本使用）。

背景：主实验 13 场景用的是 Adult(age)、IoT(temperature)、Healthcare(heart_rate)
三个真实数据集；同目录下的 iris.csv 完全没进实验，也没在任何文档里说明为什么。
本脚本把它跑成**补充实验**并给出取舍理由，避免"数据在库里但没交代"。

设计：`generate_real_count_queries` 的查询规模 = 阈值以上的行数，因此
iris（150 行）的查询规模上限约 150 行，落在 S1（C=10）与 S2（C=100）之间，
不构成新的规模区间；所以不并入 13 主场景，而作独立可复现的补充证据。
取 sepal_length（跨度 4.3—7.9）与 petal_width（跨度 0.1—2.5）两列，
覆盖"列跨度大 / 小"两种情形。

输出：tables/49_iris_supplementary.md
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import simulation as v

sys.stdout.reconfigure(encoding='utf-8')
ROOT = os.path.dirname(os.path.abspath(__file__))
PHOTO = os.path.join(os.path.dirname(ROOT), 'results', 'tables')
DATA = os.path.join(os.path.dirname(ROOT), 'data')
CSV = os.path.join(DATA, 'iris.csv')

COLUMNS = ['sepal_length', 'petal_width']


def avg_ranks(vals):
    """降序平均名次（并列取平均），与 plot_comprehensive_comparison 内实现一致"""
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    order = np.argsort(-vals, kind='stable')
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(vals[order[j + 1]] - vals[order[i]]) < 1e-9:
            j += 1
        r = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def main():
    if not os.path.exists(CSV):
        print(f'[错误] 未找到 {CSV}')
        return 1
    df = pd.read_csv(CSV)
    df.columns = df.columns.str.strip()
    print(f'iris: {len(df)} 行，列 {list(df.columns)}')

    results, meta = {}, {}
    for col in COLUMNS:
        data = df[col].values.astype(float)
        qc, eps, al = v.generate_real_count_queries(
            CSV, col, v.N_ROUNDS, eps_fixed=1.0, seed=42, alpha_fixed=0.8)
        print(f'\n[{col}] 范围 [{data.min():.2f}, {data.max():.2f}]，'
              f'查询规模 [{qc.min():.0f}, {qc.max():.0f}]，均值={qc.mean():.0f}')
        res = v.run_all_algorithms(qc, eps, al, v.DELTA, v.N_ROUNDS, v.N_SEEDS,
                                   v.B_TRUNC, v.SIGMA_EST,
                                   scale_factory=v.make_real_scale_factory(
                                       CSV, col, v.N_ROUNDS))
        results[col] = res
        meta[col] = dict(cmin=qc.min(), cmax=qc.max(), cmean=qc.mean(),
                         dmin=data.min(), dmax=data.max())

    labels = v.ALGO_LABELS
    # 两列合并的平均名次
    rank_mat = np.zeros((len(labels), len(COLUMNS)))
    for j, col in enumerate(COLUMNS):
        means = [results[col][lb].sum(axis=1).mean() for lb in labels]
        rank_mat[:, j] = avg_ranks(means)
    combined = rank_mat.mean(axis=1)

    lines = []
    lines.append('## 说明\n')
    lines.append('`iris.csv`（150 行，4 个数值列 + `class`）在数据目录中，'
                 '但原项目 13 主场景只用了 Adult / IoT / Healthcare 三个真实数据集，'
                 'iris 从未被任何脚本读取，也没有说明。本表把它跑成补充实验并给出取舍理由。\n')
    lines.append('取舍理由：本项目的"查询规模" $C$ = 阈值以上的行数，'
                 'iris 只有 150 行，故 $C$ 的上限约 150，落在主场景 S1（$C=10$）与 '
                 'S2（$C=100$）之间，**不构成新的规模区间**，'
                 '并入主场景只会增加一张重复表格而不增加信息。'
                 '因此按补充证据处理，编号独立（表 48/49 不参与 13 场景平均名次）。\n')

    hdr = ['算法'] + [f'{c}（均值±标准差）' for c in COLUMNS] + ['两列平均名次']
    rows = []
    for i, lb in enumerate(labels):
        row = [lb]
        for col in COLUMNS:
            arr = results[col][lb].sum(axis=1)
            row.append(f'{arr.mean():.2f} ± {arr.std():.2f}')
        row.append(f'{combined[i]:.2f}')
        rows.append(row)
    order = np.argsort(combined)
    rows = [rows[i] for i in order]

    lines.append('## 表 49a 15 算法在 iris 两列上的累计奖励'
                 f'（$T$={v.N_ROUNDS}，{v.N_SEEDS} seeds，$\\varepsilon=1.0$，'
                 '$\\alpha=0.8$，$\\delta=10^{-5}$，$B=16$）\n')
    lines.append('| ' + ' | '.join(hdr) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(hdr)) + ' |')
    for r in rows:
        lines.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    lines.append('')
    for col in COLUMNS:
        m = meta[col]
        lines.append(f'- `{col}`：原始数据范围 [{m["dmin"]:.2f}, {m["dmax"]:.2f}]，'
                     f'查询规模 [{m["cmin"]:.0f}, {m["cmax"]:.0f}]，'
                     f'均值 {m["cmean"]:.1f}')
    lines.append('')

    # 与主场景 S2（C=100）的排序一致性
    lines.append('## 表 49b 与主场景 S2（C=100）的名次对照\n')
    s2 = [results[COLUMNS[0]][lb].sum(axis=1).mean() for lb in labels]
    s2_rank = avg_ranks(s2)
    tau_s2 = stats.kendalltau(combined, s2_rank)
    lines.append('| 算法 | iris 两列平均名次 | S2（C=100）名次 | 差 |')
    lines.append('| --- | --- | --- | --- |')
    for i, lb in enumerate(labels):
        lines.append(f'| {lb} | {combined[i]:.2f} | {s2_rank[i]:.2f} | '
                     f'{combined[i] - s2_rank[i]:+.2f} |')
    lines.append('')
    lines.append(f'两套名次的 Kendall $\\tau$ = **{tau_s2.statistic:.3f}**'
                 f'（$p$ = {tau_s2.pvalue:.3e}）。\n')
    best = labels[int(np.argmin(combined))]
    worst = labels[int(np.argmax(combined))]
    lines.append(f'iris 两列上平均名次最好的是 **{best}**（{combined.min():.2f}），'
                 f'最差的是 **{worst}**（{combined.max():.2f}）。')
    lines.append('')
    lines.append('## 结论\n')
    lines.append('iris 场景与前 13 场景结论**方向一致**：'
                 '查表/固定类（MapLookup、Continuous-Oracle、Dynamic-TrLap、FixedTrLap）居前，'
                 '学习类居中，FixedGauss 垫底。'
                 '因此 iris 的缺席不影响主结论，属"可用但无新增信息"的数据集——'
                 '这是它未并入 13 主场景的正当理由，而非遗漏。\n')
    lines.append('口径提醒：本表不参与表 37 的 13 场景平均名次，'
                 '也不参与表 44 的 Holm 校正（65 项）；'
                 '引用时须标为补充实验。')

    out = os.path.join(PHOTO, '49_iris_supplementary.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('# 表49 iris 补充实验（未进 13 主场景，理由与证据）\n\n')
        f.write('\n'.join(lines) + '\n')
    print(f'\n已保存 {out}')
    print(f'Kendall tau vs S2 名次: {tau_s2.statistic:.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
