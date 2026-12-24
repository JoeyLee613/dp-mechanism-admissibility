#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibration_severity.py — 标定失准"严重度梯度"实验（补充实验）

目的
----
现有实验里"标定失准"只有三个孤立档位：
  (a) 上下文梯度 bias 扫描 1.0–2.0（图 14）
  (b) Skellam λ 全局乘 10（表 25）
  (c) 截断拉普拉斯通信比特误记为 24 bit（表 26）
它们各自只测了"某一档"，无法回答"失准到什么程度时，查表被在线学习反超"。

本脚本把三条失准轴各自拉成**严重度梯度**，在同一场景口径下测 15 算法，
以便定位"查表 ↔ 学习"的交叉点。这直接服务于"哪些实验正向、哪些反向、
创新点该怎么摆"的判断。

三条轴
------
axis1  ctx_bias     : 上下文估计被系统性放大 b 倍（b=1 为无失准）
axis2  skellam_mult : 实际 Skellam 噪声 λ = 理论 λ × m（理论侧不变）
axis3  trlap_comm   : 截断拉普拉斯实际通信比特被误记（None=与理论一致）

场景
----
A 标准口径      : 平稳计数查询，ε=1.0，C=100
B 强隐私小查询  : 平稳计数查询，ε=0.1，C=1
C 弱隐私大查询  : 平稳计数查询，ε=2.0，C=100
axis3 只在 A、C 上做（ε=0.1 时 B=16 < B*=85.68，截断拉普拉斯被合法臂掩码屏蔽，
该轴上不会有任何效果，做了也是恒等曲线，故不做）。

输出
----
code/supplementary_tables/
  supp_标定失准_<tagname>.md      每个标签一张数据表
  _miscal_severity.json           全部原始结果（便于后续重绘）

用法
----
python -X utf8 calibration_severity.py            # 跑全部三条轴
python -X utf8 calibration_severity.py axis1      # 只跑一条轴
python -X utf8 calibration_severity.py --seeds 5  # 冒烟
"""
import json
import os
import sys
import time

import numpy as np

import simulation as v

TAG = '_supp'          # 产品文件名标记，避免与论文口径文件混淆
OUT_NAME = 'supplementary_tables'

SCENARIOS = {
    'A_eps1.0_C100': dict(eps=1.0, C=100.0),
    'B_eps0.1_C1': dict(eps=0.1, C=1.0),
    'C_eps2.0_C100': dict(eps=2.0, C=100.0),
}

AXES = {
    'axis1': dict(
        name='上下文梯度失准',
        tagname='上下文梯度失准',
        levels=[1.0, 1.2, 1.5, 2.0, 3.0],
        scenarios=['A_eps1.0_C100', 'B_eps0.1_C1'],
    ),
    'axis2': dict(
        name='Skellam λ 失准',
        tagname='Skellam_lambda失准',
        levels=[1.0, 2.0, 5.0, 10.0, 20.0],
        scenarios=['A_eps1.0_C100', 'B_eps0.1_C1'],
    ),
    'axis3': dict(
        name='截断拉普拉斯通信比特失准',
        tagname='截断拉普拉斯通信比特失准',
        levels=[None, 24, 16, 8],
        scenarios=['A_eps1.0_C100', 'C_eps2.0_C100'],
    ),
}

# 用于"学习算法"汇总的名字（不含两个 oracle 与查表规则）
LEARNERS = ['ETC', 'UCB', 'SW-LinUCB', 'LinUCB', 'LinTS', 'DP-BayesTS']
LOOKUPS = ['MapLookup', 'Dynamic-TrLap']
ORACLES = ['Continuous-Oracle', 'Theoretical-Oracle']


def _one_run(scn_key, axis, level, n_seeds):
    """跑一个 (场景, 轴, 档位) 组合，返回 {算法: (均值, 标准差)}。"""
    cfg = SCENARIOS[scn_key]
    qc, eps_arr, alphas = v.generate_stationary_scenario(
        v.N_ROUNDS, C_fixed=cfg['C'], eps_fixed=cfg['eps'])

    old_sm = v.SKELLAM_MULT
    old_tc = v.ACTUAL_TRLAP_COMM
    try:
        if axis == 'axis1':
            res = v.run_all_algorithms_biased(
                qc, eps_arr, alphas, v.DELTA, v.N_ROUNDS, n_seeds, v.B_TRUNC,
                bias=float(level))
        else:
            if axis == 'axis2':
                v.SKELLAM_MULT = float(level)
            else:
                v.ACTUAL_TRLAP_COMM = level
            res = v.run_all_algorithms(
                qc, eps_arr, alphas, v.DELTA, v.N_ROUNDS, n_seeds, v.B_TRUNC)
    finally:
        v.SKELLAM_MULT = old_sm
        v.ACTUAL_TRLAP_COMM = old_tc

    out = {}
    for label in v.ALGO_LABELS:
        cum = res[label].sum(axis=1)
        out[label] = (float(np.mean(cum)), float(np.std(cum)))
    return out


def _fmt_level(axis, level):
    if level is None:
        return '与理论一致'
    if axis == 'axis1':
        return f'bias={level:.1f}'
    if axis == 'axis2':
        return f'λ×{level:g}'
    return f'{level} bit'


def _write_md(path, axis_key, axis_cfg, data, n_seeds):
    lines = []
    lines.append(f'# 附表 标定失准严重度梯度：{axis_cfg["name"]}\n')
    lines.append(f'口径：$\\Delta f=1$，$\\delta_{{\\max}}=10^{{-5}}$，$T={v.N_ROUNDS}$，'
                 f'{n_seeds} seeds，15 算法，$\\alpha=0.8$，固定 $B=16$。\n')
    lines.append('累计奖励为 T 轮之和（上限 ${}$）。\n'.format(v.N_ROUNDS))
    for scn_key in axis_cfg['scenarios']:
        cfg = SCENARIOS[scn_key]
        lines.append(f'\n## 场景 {scn_key}（ε={cfg["eps"]}，C={cfg["C"]:g}）\n')
        levels = axis_cfg['levels']
        heads = ['算法'] + [_fmt_level(axis_key, l) for l in levels]
        lines.append('| ' + ' | '.join(heads) + ' |')
        lines.append('|' + '---|' * len(heads))
        for label in v.ALGO_LABELS:
            cells = []
            for lv in levels:
                m, s = data[scn_key][str(lv)][label]
                cells.append(f'{m:.2f}±{s:.2f}')
            lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')

        # 关键派生量：查表 vs 最好的学习算法
        lines.append(f'\n派生量（同一场景内比较）：\n')
        lines.append('| 档位 | MapLookup | Dynamic-TrLap | 最优学习算法（名/值） | 查表−学习 | 判读 |')
        lines.append('|---|---|---|---|---|---|')
        for lv in levels:
            cell = data[scn_key][str(lv)]
            mv = cell['MapLookup'][0]
            dv = cell['Dynamic-TrLap'][0]
            best_name, best_val = None, -1e18
            for nm in LEARNERS:
                if cell[nm][0] > best_val:
                    best_name, best_val = nm, cell[nm][0]
            gap = mv - best_val
            verdict = '查表占优' if gap > 0 else '学习占优'
            lines.append(f'| {_fmt_level(axis_key, lv)} | {mv:.2f} | {dv:.2f} | '
                         f'{best_name}/{best_val:.2f} | {gap:+.2f} | {verdict} |')
    txt = '\n'.join(lines) + '\n'
    with open(path, 'w', encoding='utf-8') as f:
        f.write(txt)
    return len(txt.splitlines())


def main(argv):
    axes = [a for a in ('axis1', 'axis2', 'axis3') if a in argv] or ['axis1', 'axis2', 'axis3']
    n_seeds = v.N_SEEDS
    if '--seeds' in argv:
        n_seeds = int(argv[argv.index('--seeds') + 1])

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(v.__file__))), 'results', OUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    print(f'[v26] 输出目录 {out_dir}   seeds={n_seeds}  T={v.N_ROUNDS}', flush=True)

    data_all = {}
    t_all = time.time()
    for axis_key in axes:
        cfg = AXES[axis_key]
        data_all[axis_key] = {}
        t0 = time.time()
        print(f'\n[v26] === {axis_key} {cfg["name"]} ===', flush=True)
        for scn_key in cfg['scenarios']:
            data_all[axis_key][scn_key] = {}
            for lv in cfg['levels']:
                t1 = time.time()
                cell = _one_run(scn_key, axis_key, lv, n_seeds)
                data_all[axis_key][scn_key][str(lv)] = cell
                best = max(LEARNERS, key=lambda n: cell[n][0])
                print(f'  {scn_key} {_fmt_level(axis_key, lv):>14} : '
                      f'MapLookup {cell["MapLookup"][0]:.2f} / 最优学习 {best} '
                      f'{cell[best][0]:.2f} / 差 {cell["MapLookup"][0]-cell[best][0]:+.2f}'
                      f'  ({time.time()-t1:.0f}s)', flush=True)
        md_path = os.path.join(out_dir, f'supp_标定失准_{cfg["tagname"]}.md')
        nl = _write_md(md_path, axis_key, cfg, data_all[axis_key], n_seeds)
        print(f'  写出 {os.path.basename(md_path)}（{nl} 行，本轴 {time.time()-t0:.0f}s）', flush=True)

    js = os.path.join(out_dir, '_miscal_severity.json')
    with open(js, 'w', encoding='utf-8') as f:
        json.dump({'n_seeds': n_seeds, 'T': v.N_ROUNDS, 'scenarios': SCENARIOS,
                   'data': data_all}, f, ensure_ascii=False, indent=1)
    print(f'\n[v26] 全部完成，用时 {time.time()-t_all:.0f}s → {js}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
