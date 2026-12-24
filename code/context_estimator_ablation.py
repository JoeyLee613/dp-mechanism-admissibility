"""上下文估计器消融实验（假设 1′ 的三种实现，统一施加于全部 13 个场景）。

问题
----
主实验里"上下文" Ĉ_t 由 PlannerScaleEstimator 给出：
    Ĉ_t = (1-λ)·Ĉ_{t-1} + λ·|q̂_t|,  λ = 0.2,  Ĉ_0 = 0
其中 q̂_t 是**本轮被选中机制**的 DP 发布值。这带来两个隐患：
  1. **噪声偏置**：Ĉ 估计的是 |q̂| 的期望，而 E|q̂| ≥ |E q̂|，偏置随机制噪声增大而增大，
     于是"上下文质量"依赖策略选了什么机制（内生性）；
  2. **滞后**：λ=0.2 意味着约 5 轮的冷启动偏差。
真实数据场景（S9–S11）另用 DPHistScaleEstimator，与合成场景口径不同，
导致"场景间比较"里混入了估计器差异。

做法
----
把估计器换成三种**统一施加于全部 13 个场景**的实现，其余一切不变：

  V1 ewma_noisy   Ĉ_t = (1-λ)Ĉ_{t-1} + λ|q̂_t|         —— 现行实现（含噪声+滞后）
  V2 ewma_clean   Ĉ_t = (1-λ)Ĉ_{t-1} + λ|q_t|          —— 只保留滞后，去掉噪声
  V3 oracle       Ĉ_t = |q_t|                          —— 无滞后无噪声（信息上界）

V2 与 V1 之差 = 噪声偏置；V3 与 V2 之差 = 滞后代价。V1 在合成场景应与现行
表 03–06/08/10/11 逐位一致（自校验），在真实数据场景与表 07/09 的差异即
"EWMA vs DP 直方图"的口径差。

实现方式
--------
不打补丁改常量，运行时覆盖模块级全局量与函数：
  v.PHOTO_DIR = variant_<variant>   （独立目录，绝不覆盖 tables/）
  v.VARIANT   = <variant>                （进结果缓存签名）
  v._make_scale_est = patched            （统一估计器）
  v.run_all_algorithms / _biased 包一层，捕获每个场景的真实 q 序列

用法
----
python -X utf8 context_estimator_ablation.py v1|v2|v3
输出：code/variant_<variant>/ 与 _ablation_<variant>.json
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

import numpy as np

import simulation as v

ROOT = os.path.dirname(os.path.abspath(__file__))

VARIANTS = {
    'v1': 'ewma_noisy',
    'v2': 'ewma_clean',
    'v3': 'oracle',
}

# 场景标签按"首次出现"顺序分配（同一次运行内，同一场景签名只记一次）。
# 每项 = (函数名, 该函数应新产出几个场景签名)。
# 注意 plot_comprehensive_comparison 覆盖全部 13 个场景，其中 S1–S6、S8–S11 此前已算过
# （命中缓存），新出现的是 S7（α=0.5）、S12、S13（误设*），故计 3。
# 后面两个专用误设函数应当全部命中缓存，故计 0 —— 这是一个"缓存一致性"的额外检查。
PLAN = [
    ('plot_count_query_scenario', 3),
    ('plot_mean_query_scenario', 1),
    ('plot_nonstationary_eps_scenario', 1),
    ('plot_dynamic_alpha_scenario', 1),
    ('plot_adult_scenario', 1),
    ('plot_composite_nonstationary_scenario', 1),
    ('plot_multi_real_dataset_scenario', 2),
    ('plot_comprehensive_comparison', 3),
    ('plot_model_misspecification_scenario', 0),
    ('plot_model_misspecification_nonstationary_scenario', 0),
]

# 与 PLAN 的"新签名出现顺序"一一对应的标签
LABELS = ['S1_C10', 'S2_C100', 'S3_C5000', 'S4_mean', 'S5_eps_switch', 'S6_alpha_switch',
          'S8_adult', 'S9_composite', 'S10_iot', 'S11_healthcare', 'S7_alpha05',
          'S12_misspec', 'S13_misspec_ns']


class _Base:
    def current(self):
        self._t += 1
        return self.value

    def update(self, release_value):
        raise NotImplementedError


class EWMANoisy(_Base):
    """V1：现行实现，对 |q̂| 做 EWMA（含 DP 噪声）。"""

    def __init__(self, lam=0.2):
        self.lam, self.value, self._t = lam, 0.0, 0

    def update(self, release_value):
        self.value = (1.0 - self.lam) * self.value + self.lam * abs(float(release_value))


class EWMAClean(_Base):
    """V2：对真实 |q| 做 EWMA（同一滞后，去掉噪声偏置）。"""

    def __init__(self, lam=0.2):
        self.lam, self.value, self._t = lam, 0.0, 0

    def update(self, release_value):
        q = v._CAPTURED_Q
        t = self._t - 1
        truth = abs(float(q[t])) if q is not None and 0 <= t < len(q) else 0.0
        self.value = (1.0 - self.lam) * self.value + self.lam * truth


class OracleClean(_Base):
    """V3：直接用 |q_t|（无滞后、无噪声，信息上界）。"""

    def __init__(self):
        self.value, self._t = 0.0, 0

    def current(self):
        q = v._CAPTURED_Q
        t = self._t
        self._t += 1
        if q is None or t >= len(q):
            return 0.0
        return abs(float(q[t]))

    def update(self, release_value):
        pass


def main(argv):
    key = (argv[1] if len(argv) > 1 else 'v1').lower()
    if key not in VARIANTS:
        print(f'未知变体 {key}，可选：{list(VARIANTS)}')
        return 2
    name = VARIANTS[key]
    tag = os.environ.get('V25_TAG', '')
    out = os.path.join(os.path.dirname(ROOT), 'results', f'variant_{key}{tag}')
    os.makedirs(out, exist_ok=True)

    v.PHOTO_DIR = out
    v.VARIANT = f'ablation_{key}'
    v._CAPTURED_Q = None

    cls = {'v1': EWMANoisy, 'v2': EWMAClean, 'v3': OracleClean}[key]
    v._make_scale_est = lambda seed: cls()

    records = {}
    seen = []

    def _sig(qc, eps, al, bias=None):
        import hashlib
        h = hashlib.md5()
        for arr in (qc, eps, al):
            a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
            h.update(a.tobytes())
        # 误设场景与 S2 的 (qc,eps,alphas) 完全相同，只有 bias 不同，
        # 因此 bias 必须进签名，否则会把误设场景误认成 S2。
        h.update(f'|{v.VARIANT}|{v.N_ROUNDS}|{v.N_SEEDS}|bias={bias}'.encode())
        return h.hexdigest()

    def _capture(qc, eps, al, res, bias=None):
        """把一次场景运行的结果记下来（均值±标准差与名次）。同一场景签名只记一次。"""
        s = _sig(qc, eps, al, bias)
        if s in records:
            return
        algos = [a for a in v.ALGO_LABELS]
        means, stds = {}, {}
        for a in algos:
            arr = np.asarray(res[a], dtype=float)
            tot = arr.sum(axis=1)                      # 每个种子的累计奖励
            means[a] = float(tot.mean())
            stds[a] = float(tot.std(ddof=0))
        order = sorted(algos, key=lambda a: -means[a])
        ranks = {a: 0.0 for a in algos}
        # 并列取平均名次
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and abs(means[order[j + 1]] - means[order[i]]) < 1e-9:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        idx = len(seen)
        if idx >= len(LABELS):
            raise RuntimeError(f'新场景签名数超过计划 {len(LABELS)}，无法标注')
        seen.append(s)
        records[s] = {'scenario': LABELS[idx], 'idx': idx,
                      'qc_head': [float(x) for x in np.asarray(qc, dtype=float)[:5]],
                      'means': means, 'stds': stds, 'ranks': ranks}

    _orig_plain = v.run_all_algorithms
    _orig_biased = v.run_all_algorithms_biased

    def wrapped_plain(qc, eps, al, delta, n_rounds, n_seeds, B, sigma_est=1.0,
                      scale_factory=None):
        v._CAPTURED_Q = np.asarray(qc, dtype=float)
        res = _orig_plain(qc, eps, al, delta, n_rounds, n_seeds, B,
                          sigma_est=sigma_est, scale_factory=scale_factory)
        _capture(qc, eps, al, res, None)
        return res

    def wrapped_biased(qc, eps, al, delta, n_rounds, n_seeds, B, sigma_est=1.0,
                       bias=1.2, scale_factory=None):
        v._CAPTURED_Q = np.asarray(qc, dtype=float)
        res = _orig_biased(qc, eps, al, delta, n_rounds, n_seeds, B,
                           sigma_est=sigma_est, bias=bias, scale_factory=scale_factory)
        _capture(qc, eps, al, res, bias)
        return res

    v.run_all_algorithms = wrapped_plain
    v.run_all_algorithms_biased = wrapped_biased

    t0 = time.time()
    print(f'[v25] 变体 {key} = {name}；输出 {out}')
    for fn_name, n_expected in PLAN:
        before = len(seen)
        getattr(v, fn_name)()
        got = len(seen) - before
        if got != n_expected:
            print(f'✗ {fn_name} 新产出 {got} 个场景签名，计划 {n_expected} 个 —— 中止以免错标')
            return 3
        print(f'  {fn_name}: +{got} 场景（累计 {len(seen)}）  用时 {time.time()-t0:.0f}s')

    if len(seen) != len(LABELS):
        print(f'✗ 最终场景数 {len(seen)} != {len(LABELS)}')
        return 4

    payload = {'variant': key, 'name': name, 'n_seeds': v.N_SEEDS,
               'records': [records[s] for s in seen]}
    js = os.path.join(os.path.dirname(ROOT), 'results', 'derived', f'ablation_{key}.json')
    with open(js, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f'[v25] 完成 {len(records)} 个场景，用时 {time.time()-t0:.1f} s，写 {js}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
