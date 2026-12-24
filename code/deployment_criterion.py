# -*- coding: utf-8 -*-
"""
部署判据验证实验（TODO-部署判据，对应第一版审稿意见 M6）。

目标：将"机制标定置信度"操作化为一个在线可估计的量，并给出分级部署
判据（查表 / 一次性校准 / 在线学习）的阈值标定方法与验证实验。

方法：
  部署方仅持 believed（理论标定）参数。对每个 believed 合法机制在标定窗口 W
  内轮询采样，每轮：实际发布侧噪声 z'_t 按 actual 分布采样，实际复合奖励
  r_t = compute_reward(z'_t, ...)（actual=True 取真实通信）；理论期望 E_t =
  theoretical_reward_v19(..., believed 参数)。逐机制聚合相对偏差
      g_a = 1 - (Σ r_{a,t}) / (Σ E_{a,t})
  取 g = max_a g_a 作为"标定置信度"的整体统计量：g≈0 表示标定可信，
  g 大表示至少一个机制的实际效用系统性低于理论预期（失准）。该量纯在线可得，
  不依赖离线训练，也不依赖真实查询结果。

  分级规则：
      g < τ1            -> 标定可信 -> 直接查表（MapLookup 类）
      τ1 ≤ g < τ2       -> 通信类失准（一次性校准可恢复）-> 一次性工程校准
      g ≥ τ2            -> 噪声参数类失准（需在线学习）-> 在线学习

  阈值标定（数据驱动、保守）：
      τ1 = normal 场景 g 的 95% 分位 × 1.5   （控制误报：正常场景不应被判失准）
      τ2 = comm 场景 g 的 99% 分位 × 1.5     （保证通信失准不被误判为需学习）

  验证：三场景（正常 / 通信误配 / Skellam 失准）各独立产生 g，检查其落入
  预期区间的比例（分类正确率）。

场景设定复用论文 6.13/6.14 的真实失准设定：
  - 正常标定：(ε=1.0, C=100, B=16)，believed = actual
  - 通信误配：(ε=1.0, C=100, B=16)，TrLap 实际通信 = 24 比特（believed 侧按 16 比特）
  - Skellam λ×10 失准：(ε=0.1, C=1, B=⌈B*⌉ 自适应，保证 TrLap 合法)，
    Skellam 实际 λ = 10×believed（方差 10 倍，噪声参数静态失准）

输出：tables/46_deployment_criterion.md / .png
"""
import os
import numpy as np
import simulation as sim
from scipy.stats import poisson
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# M1 修复：原为 join(dirname(__file__), '..', 'tables')，即上溯一级到**项目根目录**。
# 结果是 46_deployment_criterion.{md,png} 被写进 <项目根>/tables（一个空目录，
# 由本行的 makedirs 现创），工作区 tables/ 里始终缺表 46。
PHOTO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'tables')
os.makedirs(PHOTO_DIR, exist_ok=True)

K = 5
ALPHA = 0.8
T = 4000
N_SEEDS = 30
SEED = 20260921  # 固定随机种子：保证图 46 与数据 .md 严格同源、可复现

SCENARIOS = {
    '正常标定 (ε=1.0,C=100,B=16)':
        dict(eps=1.0, C=100, B=16, mis=None, role='查表'),
    '通信误配 (ε=1.0,C=100,TrLap 24bit)':
        dict(eps=1.0, C=100, B=16, mis='comm', role='一次性校准'),
    'Skellam λ×10 失准 (ε=0.1,C=1,B=⌈B*⌉)':
        dict(eps=0.1, C=1, B=int(np.ceil(sim.compute_B_star(0.1))), mis='skel', role='在线学习'),
}


def _ssk(lam, sz):
    return poisson.rvs(lam, size=sz) - poisson.rvs(lam, size=sz)


def run_scenario(s, n_seeds=N_SEEDS, T=T):
    eps, C, B, mis = s['eps'], s['C'], s['B'], s['mis']
    denom = max(abs(C) + 1.0, sim.DELTA_F)
    gmax_all, gpool_all, per_mech_all = [], [], []
    trigger_all = []  # 触发最大 g 的机制
    for seed in range(n_seeds):
        rs = [[] for _ in range(K)]
        es = [[] for _ in range(K)]
        for t in range(T):
            a = t % K
            sim.ACTUAL_TRLAP_COMM = 24 if mis == 'comm' else None
            if mis == 'skel' and a == 3:
                lam = 10.0 * sim.get_correct_skellam_lambda(eps) * sim.DELTA_F
                z = _ssk(lam, 1)[0]
            else:
                z = sim.sample_noise(a, sim.DELTA_F, eps, sim.DELTA, B, 1)[0]
            r = sim.compute_reward(z, C, eps, sim.DELTA, ALPHA, a, B)
            E = sim.theoretical_reward_v19(a, eps, ALPHA, denom, sim.DELTA, B)
            rs[a].append(r)
            es[a].append(E)
        gs = [1.0 - sum(rs[a]) / sum(es[a]) for a in range(K)]
        gmax_all.append(max(gs))
        trigger_all.append(int(np.argmax(gs)))
        allr = sum(sum(x) for x in rs)
        alle = sum(sum(x) for x in es)
        gpool_all.append(1.0 - allr / alle)
        per_mech_all.append(gs)
    return dict(gmax=np.array(gmax_all), gpool=np.array(gpool_all),
                per_mech=np.array(per_mech_all), trigger=np.array(trigger_all),
                denom=denom, B=B, eps=eps, C=C, mis=mis)


def main():
    np.random.seed(SEED)
    results = {name: run_scenario(s) for name, s in SCENARIOS.items()}

    normal = results['正常标定 (ε=1.0,C=100,B=16)']['gmax']
    comm = results['通信误配 (ε=1.0,C=100,TrLap 24bit)']['gmax']
    skel = results['Skellam λ×10 失准 (ε=0.1,C=1,B=⌈B*⌉)']['gmax']

    tau1 = float(np.percentile(normal, 95) * 1.5)
    tau2 = float(np.percentile(comm, 99) * 1.5)

    def classify(g):
        if g < tau1:
            return '查表'
        if g < tau2:
            return '一次性校准'
        return '在线学习'

    names = list(results.keys())
    rows = []
    correct = 0
    total = 0
    for name in names:
        g = results[name]['gmax']
        role = SCENARIOS[name]['role']
        cls = np.array([classify(x) for x in g])
        acc = float(np.mean(cls == role))
        correct += int(np.sum(cls == role))
        total += len(cls)
        rows.append([name, f'{g.mean():.4f}', f'{g.std():.4f}',
                     f'{results[name]["gpool"].mean():.4f}', role,
                     f'{acc*100:.1f}%'])
        print(f'  {name}: gmax mean={g.mean():.4f} std={g.std():.4f} '
              f'expect={role} acc={acc*100:.1f}%')

    # per-mechanism 触发（skel / comm 应分别由 Skellam / TrLap 触发）
    print('\n== 触发最大 g 的机制（各场景，名称）==')
    trig_summary = {}
    for name in names:
        trig = results[name]['trigger']
        cnt = np.bincount(trig, minlength=K)
        trig_summary[name] = cnt
        print(f'  {name}: ' + ', '.join(
            f'{sim.MECHANISM_NAMES[i]}={cnt[i]}/{N_SEEDS}' for i in range(K)))

    print(f'\n  τ1={tau1:.4f}  τ2={tau2:.4f}  总分类正确率={correct}/{total} '
          f'({correct/total*100:.1f}%)')

    # ---------- 保存原始 gmax 数组：保证图 46 与 .md 严格同源 ----------
    np.savez(os.path.join(os.path.dirname(__file__), '_deploy_raw.npz'),
             normal=results['正常标定 (ε=1.0,C=100,B=16)']['gmax'],
             comm=results['通信误配 (ε=1.0,C=100,TrLap 24bit)']['gmax'],
             skel=results['Skellam λ×10 失准 (ε=0.1,C=1,B=⌈B*⌉)']['gmax'])
    print('  已保存原始 gmax 数组: _deploy_raw.npz')

    # ---------- 图：三场景 gmax 分布（箱线图）+ 阈值线 ----------
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [results[name]['gmax'] for name in names]
    bp = ax.boxplot(data, tick_labels=[n.split(' (')[0] for n in names],
                    patch_artist=True, showmeans=True)
    for patch in bp['boxes']:
        patch.set_facecolor('#4C72B0')
        patch.set_alpha(0.6)
    ax.axhline(tau1, color='green', ls='--', lw=1.5,
               label=f'τ1={tau1:.3f}（查表/校准分界）')
    ax.axhline(tau2, color='red', ls='--', lw=1.5,
               label=f'τ2={tau2:.3f}（校准/学习分界）')
    ax.set_ylabel('标定偏差统计量 g = max_a(1 − Σr_a/ΣE_a)')
    ax.set_title('在线标定偏差统计量与分级部署判据的分离性')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.savefig(os.path.join(PHOTO_DIR, '46_deployment_criterion.png'), dpi=200)
    plt.close()

    # ---------- 写 md ----------
    blocks = []
    blocks.append(('实验设定', ['项', '取值'], [
        ['轮询机制数 K', str(K)],
        ['复合权重 α', str(ALPHA)],
        ['标定窗口 T（每场景每 seed）', str(T)],
        ['随机种子数', str(N_SEEDS)],
        ['随机种子（numpy）', str(SEED)],
        ['τ1 标定', '正常场景 g 的 95% 分位 × 1.5'],
        ['τ2 标定', '通信误配场景 g 的 99% 分位 × 1.5'],
        ['阈值', f'τ1={tau1:.4f}, τ2={tau2:.4f}'],
    ]))
    blocks.append(('表A 三场景标定偏差统计量与分级判据验证',
                   ['场景', 'gmax 均值', 'gmax std', 'pooled g 均值',
                    '预期分级', '分类正确率'], rows))
    blocks.append(('表B 触发最大 g 的机制（计数 / 30 seeds；应为失准机制）',
                   ['场景'] + sim.MECHANISM_NAMES,
                   [[name] + [str(trig_summary[name][i]) for i in range(K)]
                    for name in names]))
    blocks.append(('表C 判据语义与操作化定义', ['分级', '判据（g）', '部署动作'],
                   [['查表', f'g < {tau1:.4f}', '直接按 6.19 机制地图查表'],
                    ['一次性校准', f'{tau1:.4f} ≤ g < {tau2:.4f}',
                     '一次工程测量修正通信/参数，再查表'],
                    ['在线学习', f'g ≥ {tau2:.4f}',
                     '部署 LinUCB/SW-LinUCB 等在线学习']]))

    write_md(os.path.join(PHOTO_DIR, '46_deployment_criterion.md'),
             '标定置信度分级部署判据的实证验证', blocks)
    print('\n  已保存: 46_deployment_criterion.md / 46_deployment_criterion.png')


def write_md(path, title, blocks):
    lines = [f'# {title}', '']
    for head, cols, rows in blocks:
        lines.append(f'## {head}')
        lines.append('')
        lines.append('| ' + ' | '.join(cols) + ' |')
        lines.append('| ' + ' | '.join('---' for _ in cols) + ' |')
        for r in rows:
            lines.append('| ' + ' | '.join(str(x) for x in r) + ' |')
        lines.append('')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


if __name__ == '__main__':
    main()
