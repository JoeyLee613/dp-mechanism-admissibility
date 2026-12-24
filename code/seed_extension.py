"""种子扩充实验（准确性提升）：把主实验的随机种子数由 15 提到 30。

动机
----
主实验（表 03–11、12、13、37–40、44）用 15 个种子。平均名次上，第 1 名与第 2 名
（MapLookup 与 Dynamic-TrLap，均 3.15）、第 5 名与第 6 名（FixedTrLap 5.50 与
LinUCB 6.31）差距很小，表 12 的 bootstrap 置信区间在这些位置相互重叠。
把种子数翻倍到 30 是最直接的精度改进，且不改变任何模型设定。

做法
----
不修改 simulation.py 的任何常量，而是在本驱动脚本里改写模块级全局量：
  v.N_SEEDS   = 30     （所有 plot_* 与 run_* 在调用时读该全局量，无默认参数捕获）
  v.PHOTO_DIR = seed30_tables   （独立目录输出，绝不覆盖 results/tables/ 与 results/seed30_tables/）
  v.VARIANT   = 'seed30'           （进结果缓存签名，避免与 15 种子结果串味）

输出
----
code/seed30_tables/   —— 与 tables 完全同构的一套表与图
日志由外层脚本或本脚本重定向捕获

用法
----
python -X utf8 seed_extension.py
"""
import os
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

import simulation as v

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(ROOT), 'results', 'seed30_tables')
os.makedirs(OUT, exist_ok=True)

v.N_SEEDS = 30
v.PHOTO_DIR = OUT
v.VARIANT = 'seed30'

if __name__ == '__main__':
    t0 = time.time()
    print(f'[v24] 种子数 = {v.N_SEEDS}，输出目录 = {OUT}')
    v.main()
    dt = time.time() - t0
    print(f'[v24] 完成，用时 {dt:.1f} s（{dt/60:.1f} min）')
