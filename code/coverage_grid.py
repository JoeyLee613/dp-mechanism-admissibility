#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverage_grid.py — 覆盖补白实验（补充实验）

补两块此前没有覆盖的维度：

(1) 隐私预算 × 查询规模网格
    主对比（表 03）只做 ε=1.0 三个 C；强隐私只有 ε=0.1、C=1（表 17）。
    ε∈{0.5, 2.0} 从未做过 15 算法完整对比，导致"ε 变大/变小会怎样"只有机制层
    理论（表 01/20）而无 15 算法层证据。本脚本补 ε∈{0.5, 2.0} × C∈{10,100,5000}
    共 6 个单元，并顺带把 ε∈{0.1, 0.3} × C∈{10,100} 纳入，用于看"强隐私 + 大查询"
    这一此前完全空白的角落（ε 小时截断拉普拉斯被合法臂掩码屏蔽，机制库实际可用
    4 个）。

(2) 轮数 T 敏感性
    全部主实验都是 T=2000（部署判据用 T=4000）。累积遗憾的斜率结论、以及
    "前 250 轮 vs 终局"的探索成本判断都依赖 T。本脚本在 ε=1.0、C=100 上补
    T∈{500, 1000, 4000}，与既有 T=2000（表 03/13/13b）构成四条。

输出
----
code/supplementary_tables/
  supp_ε与C网格.md
  supp_轮数敏感性.md
  _coverage_grid.json

用法
----
python -X utf8 coverage_grid.py             # 跑全部
python -X utf8 coverage_grid.py grid        # 只跑网格
python -X utf8 coverage_grid.py rounds      # 只跑轮数
python -X utf8 coverage_grid.py --seeds 3   # 冒烟
"""
import json
import os
import sys
import time

import numpy as np

import simulation as v

OUT_NAME = 'supplementary_tables'

GRID = [
    # (eps, C)
    (0.10, 10.0), (0.10, 100.0),
    (0.30, 10.0), (0.30, 100.0),
    (0.50, 10.0), (0.50, 100.0), (0.50, 5000.0),
    (0.70, 100.0),                                   # B=16 合法性翻转区（G2）：ε≳0.7675 才合法
    (1.00, 5.0), (1.00, 15.0), (1.00, 30.0),         # MapLookup 的 Ĉ≤10 阈值附近（G3）
    (1.00, 10.0), (1.00, 100.0), (1.00, 5000.0),   # 与表 03 对齐，用于一致性核对
    (2.00, 10.0), (2.00, 100.0), (2.00, 5000.0),
]

ROUND_GRID = [500, 1000, 4000]   # T=2000 已在表 03


def _run_scn(eps, C, n_rounds, n_seeds):
    qc, eps_arr, alphas = v.generate_stationary_scenario(
        n_rounds, C_fixed=C, eps_fixed=eps)
    res = v.run_all_algorithms(qc, eps_arr, alphas, v.DELTA, n_rounds, n_seeds, v.B_TRUNC)
    out = {}
    for label in v.ALGO_LABELS:
        cum = res[label].sum(axis=1)
        out[label] = (float(np.mean(cum)), float(np.std(cum)))
    # 机制可用性：ε 小时截断拉普拉斯被 B=16 的合法臂掩码屏蔽
    mask = v.legal_arm_mask(eps, v.B_TRUNC)
    out['_legal_arms'] = [bool(x) for x in mask]
    return out


def _md_grid(path, data, n_seeds):
    L = []
    L.append('# 附表 隐私预算 × 查询规模网格（15 算法）\n')
    L.append(f'口径：$\\Delta f=1$，$\\delta_{{\\max}}=10^{{-5}}$，$T={v.N_ROUNDS}$，'
             f'{n_seeds} seeds，$\\alpha=0.8$，固定 $B=16$；平稳计数查询。\n')
    L.append('累积奖励为 T 轮之和（上限 {}）。表中"合法臂"一列给出 '
             '$(1,2,3,4,5)$ 中合法的机制数（截断拉普拉斯在 $B=16$ 下需 '
             '$\\varepsilon\\gtrsim0.7675$ 才合法）。\n'.format(v.N_ROUNDS))
    for eps in sorted({e for e, _ in GRID}):
        rows = [(C, data[f'{eps:.2f}_{C:.0f}']) for e, C in GRID if abs(e - eps) < 1e-9]
        L.append(f'\n## ε = {eps:.2f}\n')
        heads = ['算法'] + [f'C={C:g}' for C, _ in rows] + ['备注']
        L.append('| ' + ' | '.join(heads) + ' |')
        L.append('|' + '---|' * len(heads))
        for label in v.ALGO_LABELS:
            cells = []
            for C, d in rows:
                m, s = d[label]
                cells.append(f'{m:.2f}±{s:.2f}')
            note = ''
            if label == 'FixedTrLap':
                n_legal = sum(1 for _, d in rows for _ in [0])
                note = 'C 无关（固定机制）'
            L.append(f'| {label} | ' + ' | '.join(cells) + f' | {note} |')
        legal = [f'{sum(d["_legal_arms"])}/5' for _, d in rows]
        L.append('| *合法臂数* | ' + ' | '.join(legal) + ' | 越高越能用到截断拉普拉斯 |')
    txt = '\n'.join(L) + '\n'
    with open(path, 'w', encoding='utf-8') as f:
        f.write(txt)
    return len(txt.splitlines())


def _md_rounds(path, data, n_seeds):
    L = []
    L.append('# 附表 轮数 T 敏感性\n')
    L.append(f'口径：平稳计数查询，ε=1.0，C=100，$\\Delta f=1$，$\\delta_{{\\max}}=10^{{-5}}$，'
             f'{n_seeds} seeds，$\\alpha=0.8$，固定 $B=16$。\n')
    L.append('同时给"累计奖励"与"每轮平均奖励"两个列组，因为 T 不同时累计量不可直接比。\n')
    Ts = sorted(data.keys(), key=int)
    L.append('\n## 累计奖励\n')
    heads = ['算法'] + [f'T={t}' for t in Ts]
    L.append('| ' + ' | '.join(heads) + ' |')
    L.append('|' + '---|' * len(heads))
    for label in v.ALGO_LABELS:
        L.append(f'| {label} | ' + ' | '.join(
            f'{data[t][label][0]:.2f}±{data[t][label][1]:.2f}' for t in Ts) + ' |')
    L.append('\n## 每轮平均奖励\n')
    L.append('| ' + ' | '.join(heads) + ' |')
    L.append('|' + '---|' * len(heads))
    for label in v.ALGO_LABELS:
        L.append(f'| {label} | ' + ' | '.join(
            f'{data[t][label][0]/int(t):.4f}' for t in Ts) + ' |')
    txt = '\n'.join(L) + '\n'
    with open(path, 'w', encoding='utf-8') as f:
        f.write(txt)
    return len(txt.splitlines())


def main(argv):
    do = [x for x in ('grid', 'rounds') if x in argv] or ['grid', 'rounds']
    n_seeds = v.N_SEEDS
    if '--seeds' in argv:
        n_seeds = int(argv[argv.index('--seeds') + 1])
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(v.__file__))), 'results', OUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    print(f'[v27] 输出 {out_dir}  seeds={n_seeds}', flush=True)
    t_all = time.time()
    payload = {'n_seeds': n_seeds, 'T': v.N_ROUNDS}

    if 'grid' in do:
        data = {}
        print('\n[v27] === ε × C 网格 ===', flush=True)
        for eps, C in GRID:
            t0 = time.time()
            cell = _run_scn(eps, C, v.N_ROUNDS, n_seeds)
            data[f'{eps:.2f}_{C:.0f}'] = cell
            best = max(v.ALGO_LABELS, key=lambda n: cell[n][0])
            print(f'  ε={eps:.2f} C={C:>6g} : 最优 {best:<18} {cell[best][0]:.2f} | '
                  f'MapLookup {cell["MapLookup"][0]:.2f} | LinUCB {cell["LinUCB"][0]:.2f} '
                  f'| 合法臂 {sum(cell["_legal_arms"])}/5  ({time.time()-t0:.0f}s)', flush=True)
        p = os.path.join(out_dir, 'supp_ε与C网格.md')
        print(f'  写出 {os.path.basename(p)}（{_md_grid(p, data, n_seeds)} 行）', flush=True)
        payload['grid'] = data

    if 'rounds' in do:
        data = {}
        print('\n[v27] === T 敏感性（ε=1.0，C=100）===', flush=True)
        for T in ROUND_GRID:
            t0 = time.time()
            data[str(T)] = _run_scn(1.0, 100.0, T, n_seeds)
            best = max(v.ALGO_LABELS, key=lambda n: data[str(T)][n][0])
            print(f'  T={T:<5} : 最优 {best:<18} {data[str(T)][best][0]:.2f} | '
                  f'每轮 {data[str(T)][best][0]/T:.4f}  ({time.time()-t0:.0f}s)', flush=True)
        p = os.path.join(out_dir, 'supp_轮数敏感性.md')
        print(f'  写出 {os.path.basename(p)}（{_md_rounds(p, data, n_seeds)} 行）', flush=True)
        payload['rounds'] = data

    js = os.path.join(out_dir, '_coverage_grid.json')
    with open(js, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f'\n[v27] 完成，用时 {time.time()-t_all:.0f}s → {js}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
