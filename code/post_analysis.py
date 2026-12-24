# -*- coding: utf-8 -*-
"""主仿真完成后的派生数据文件生成：37/38/39/40/41。

依赖 tables/ 中由主仿真生成的 12_comprehensive.md、27_explore_decomp.md、
25_het_misspec_skellam.md、26_het_misspec_comm.md、17_strong_privacy.md 等；
39 需要重跑一次通信误配场景（MeasureCorrectLookup vs FixedSkellam）。
"""
import os
import re
import sys

import numpy as np
from scipy import stats

# M1 修复：原为 dirname(dirname(abspath(__file__)))，即上溯两级。
# 迁移后 simulation.py 与本文件**同级**（都在 code/ 下），
# 上溯两级会指向 01_客观信息汇编.md 所在目录，导致
#   ModuleNotFoundError: No module named 'simulation'
# 且 PHOTO 指向不存在的 ROOT/tables。改为取本文件所在目录。
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
PHOTO = os.path.join(os.path.dirname(ROOT), 'results', 'tables')
sys.stdout.reconfigure(encoding='utf-8')

import simulation as v

ALGOS = v.ALGO_LABELS


def write_md(path, title, headers, rows):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {title}\n\n')
        f.write('| ' + ' | '.join(headers) + ' |\n')
        f.write('| ' + ' | '.join(['---'] * len(headers)) + ' |\n')
        for r in rows:
            f.write('| ' + ' | '.join(str(x) for x in r) + ' |\n')


def parse(path):
    heads, rows = None, []
    for ln in open(path, encoding='utf-8'):
        if not ln.startswith('|'):
            continue
        c = [x.strip() for x in ln.strip().strip('|').split('|')]
        if heads is None:
            heads = c
            continue
        if all(set(x) <= set('-: ') for x in c):
            continue
        rows.append(c)
    return heads, rows


def diff_row(name, vals, avg):
    learn = {'LinUCB', 'SW-LinUCB', 'LinTS', 'DP-BayesTS', 'UCB', 'ETC'}
    lookup = {'MapLookup', 'Dynamic-TrLap', 'Theoretical-Oracle',
              'Continuous-Oracle', 'FixedTrLap', 'FixedSkellam', 'FixedLap',
              'FixedGauss', 'Random'}
    grp = '学习类' if name in learn else ('查表/固定类' if name in lookup else '—')
    return [name, grp] + [f'{x:.1f}' for x in vals[:13]] + [f'{avg:.2f}']


def ranking_full():
    h, r = parse(os.path.join(PHOTO, '12_comprehensive.md'))
    scen = h[1:-1]
    out = []
    for row in r:
        try:
            vals = [float(x) for x in row[1:-1]]
            avg = float(row[-1])
        except (ValueError, IndexError):
            continue
        out.append(diff_row(row[0], vals, avg))
    out.sort(key=lambda x: float(x[-1]))
    write_md(os.path.join(PHOTO, '37_ranking_full.md'),
             '表37 完整 15 算法平均名次（13 个综合场景，15 seeds；按平均名次升序）',
             ['算法', '类别'] + list(scen) + ['平均名次'], out)
    print('37 done, best=', out[0][0], out[0][-1])


def gap_decomposition():
    h, r = parse(os.path.join(PHOTO, '27_explore_decomp.md'))
    seglen = {'第 1—200 轮': 200, '第 201—1000 轮': 800, '第 1001—2000 轮': 1000}
    rows = []
    total = 0.0
    for x in r:
        L = seglen[x[0]]
        gap = float(x[3])
        contrib = gap * L
        total += contrib
        rows.append([x[0], x[1], x[2], f'{gap:.4f}', str(L), f'{contrib:.3f}', ''])
    for x in rows:
        x[6] = f'{float(x[5]) / total * 100:.1f}%'
    write_md(os.path.join(PHOTO, '38_gap_decomposition.md'),
             '表38 学习与查表策略差距的两种口径分解（C=100 平稳场景）',
             ['轮次段', 'LinUCB 平均奖励', 'Dynamic-TrLap 平均奖励',
              '单轮差距', '段长', '差距×段长', '占总差距比例'], rows)
    gaps = [float(x[3]) for x in rows]
    t, p = stats.ttest_rel(gaps, np.zeros(len(gaps)))
    print(f'38 done; seg gaps={gaps} t={t:.3f} p={p:.3f}')


def tost_equivalence():
    qc, eps, al = v.generate_stationary_scenario(v.N_ROUNDS, C_fixed=100)
    prev = v.ACTUAL_TRLAP_COMM
    v.ACTUAL_TRLAP_COMM = 24
    fs, _ = v.run_fixed_skellam(qc, eps, al, v.DELTA, v.N_ROUNDS,
                                n_seeds=v.N_SEEDS, B=v.B_TRUNC)
    mc, _, _ = v.run_measure_correct_lookup(qc, eps, al, v.DELTA, v.N_ROUNDS,
                                            v.N_SEEDS, v.B_TRUNC)
    v.ACTUAL_TRLAP_COMM = prev
    a = mc.sum(axis=1)
    b = fs.sum(axis=1)
    d = a - b
    n = len(d)
    df = n - 1
    mean_d = d.mean()
    se = stats.sem(d)
    margin = 0.01 * b.mean()
    t1, p1 = stats.ttest_rel(a, b)
    t_low = (mean_d + margin) / se
    t_up = (mean_d - margin) / se
    p_low = stats.t.sf(t_low, df)
    p_up = stats.t.cdf(t_up, df)
    p_tost = max(p_low, p_up)
    ci = stats.t.interval(0.95, df, loc=mean_d, scale=se)
    dz = mean_d / (d.std(ddof=1) + 1e-12)
    rows = [
        ['MeasureCorrectLookup 均值', f'{a.mean():.2f}', f'{a.std():.2f}'],
        ['FixedSkellam 均值', f'{b.mean():.2f}', f'{b.std():.2f}'],
        ['差值均值', f'{mean_d:.4f}', '—'],
        ['95% 置信区间', f'[{ci[0]:.2f}, {ci[1]:.2f}]', '—'],
        ['差值检验 t / p', f'{t1:.3f}', f'{p1:.3f}'],
        ['Cohen\'s d_z', f'{dz:.3f}', '—'],
        ['TOST 等价边界 Δ（预注册 ±1%）', f'±{margin:.2f}', '—'],
        ['TOST p（两单侧最大）', f'{p_tost:.4f}',
         '等价' if p_tost < 0.05 else '不能声称等价'],
    ]
    write_md(os.path.join(PHOTO, '39_tost_equivalence.md'),
             '表39 一次性校准查表与最优固定规则的等价性检验（通信误配 24 比特，'
             f'{v.N_SEEDS} seeds）', ['量', '值', '标准差'], rows)
    print(f'39 done; d={mean_d:.3f} ci[{ci[0]:.2f},{ci[1]:.2f}] TOST p={p_tost:.4f}')


def subgroup_recovery():
    h, r = parse(os.path.join(PHOTO, '25_het_misspec_skellam.md'))
    data = {x[0].replace('**', ''): (float(x[1]), float(x[2])) for x in r}
    groups = {
        '查表/固定（按失准理论决策）': ['FixedSkellam', 'MapLookup',
                                        'Theoretical-Oracle', 'Continuous-Oracle'],
        '固定但避开受损机制': ['Dynamic-TrLap'],
        '学习类（上下文/贝叶斯）': ['LinUCB', 'SW-LinUCB', 'LinTS', 'DP-BayesTS'],
        '学习类（无上下文/承诺）': ['ETC', 'UCB'],
        '其余固定基线': ['Random', 'FixedLap', 'FixedTrLap', 'FixedGauss'],
    }
    damage = data['FixedSkellam'][0]
    rows = []
    for g, members in groups.items():
        for m in members:
            if m in data:
                val, sd = data[m]
                rows.append([g, m, f'{val:.2f}', f'{sd:.2f}',
                             f'{(val - damage) / damage * 100:+.2f}%'])
    write_md(os.path.join(PHOTO, '40_subgroup_recovery.md'),
             '表40 异质误设(a)（Skellam λ 实际=10×理论，ε=0.1，C=1）按机制类别的'
             '分组恢复程度（基准：受损查表 FixedSkellam）',
             ['分组', '算法', '累计奖励', '标准差', '相对受损查表'], rows)
    print('40 done')


def sampling_ladder():
    """表 41：从表 22（唯一采样基准）派生每轮三级阶梯开销。

    M7 修复：原实现自己再测一遍（50000 次、单次重复），与表 22 的
    5×200000 协议不同，两表相差近 5 倍且无法互相解释。现改为**直接读
    表 22 落盘数值**，所以两表必然自洽；"额外评估样本数" 仍是设计参数
    （离散高斯与 Skellam 因奖励必须用独立评估样本，每轮多采一次，见 L5）。
    """
    src = os.path.join(PHOTO, '22_sampling_cost.md')
    if not os.path.exists(src):
        raise FileNotFoundError('22_sampling_cost.md 缺失，请先运行 simulation.py')
    h, r = parse(src)
    cost = {x[0].replace('**', ''): float(x[1]) for x in r}
    names = v.MECHANISM_NAMES
    missing = [n for n in names if n not in cost]
    if missing:
        raise KeyError(f'表 22 缺少机制 {missing}')
    rows = []
    for nm in names:
        n_extra = 1 if nm in ('离散高斯', 'Skellam') else 0
        rows.append([nm, f'{cost[nm]:.3f}', str(n_extra),
                     f'{cost[nm] * n_extra:.3f}', f'{cost[nm] * (1 + n_extra):.3f}'])
    total_extra = sum(cost[n] for n in ('离散高斯', 'Skellam'))
    write_md(os.path.join(PHOTO, '41_sampling_ladder.md'),
             '表41 奖励信号三级阶梯：额外评估样本的每轮开销'
             '（单次耗时取自表22 统一基准，不再独立计时）',
             ['机制', '单次采样耗时（µs）', '额外评估样本数',
              '额外开销（µs/轮）', '该轮总采样开销（µs）'], rows)
    print(f'41 done; 评估样本额外开销合计 {total_extra:.3f} µs/轮')


if __name__ == '__main__':
    for fn in [ranking_full, gap_decomposition, tost_equivalence,
               subgroup_recovery, sampling_ladder]:
        try:
            fn()
        except Exception as e:
            import traceback
            print('FAIL', fn.__name__, repr(e))
            traceback.print_exc()
    print('post done')
