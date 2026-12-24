# -*- coding: utf-8 -*-
"""v3 新增图：分级部署决策流程图（意见1 补丁建议 2）。

初始化 -> 窗口采样计算 g -> 阈值判断 -> 三分支：
  直接查表 / 一次性校准 / 触发在线学习。
输出：tables/47_deployment_flowchart.png（300 dpi，浅色底、深色字，适配浅色主题）
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

import plot_style as PS

PS.apply()

# M1 修复（四处）：原为上溯两级的 dirname(dirname(...))，指向项目根目录下的
# 空目录，流程图会写到包外。本脚本与 tables/ 同级。
PHOTO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'tables')

# ---- 配色（浅色主题） ----
C_PROC_F, C_PROC_E = '#EAF1F8', '#3B6FB6'   # 过程框
C_DEC_F,  C_DEC_E = '#FBF0DC', '#E39A3B'    # 判定菱形
C_TERM_F, C_TERM_E = '#E8F5EE', '#3E9B7A'   # 起止
C_LEARN_F, C_LEARN_E = '#F7E9E8', '#C0504D'  # 在线学习
C_INK = '#1A1A1A'
C_ARR = '#5A5A5A'
FS = 13.0      # 框内字号
FS_S = 11.5    # 分支标注字号


def box(ax, cx, cy, w, h, text, fc, ec, fs=FS, bold=False, r=0.12):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.02,rounding_size=%.3f" % r,
                       linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs,
            color=C_INK, zorder=4, fontweight='bold' if bold else 'normal',
            linespacing=1.35)
    return p


def diamond(ax, cx, cy, w, h, text, fs=FS):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, linewidth=1.4,
                         edgecolor=C_DEC_E, facecolor=C_DEC_F, zorder=3))
    ax.text(cx, cy, text, ha='center', va='center', fontsize=fs, color=C_INK, zorder=4,
            linespacing=1.3)


def arrow(ax, p0, p1, label=None, lpos=0.55, dx=0.12, dy=0.0, fs=FS_S):
    a = FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=14,
                        linewidth=1.3, color=C_ARR, zorder=2,
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    if label:
        mx = p0[0] + (p1[0] - p0[0]) * lpos + dx
        my = p0[1] + (p1[1] - p0[1]) * lpos + dy
        ax.text(mx, my, label, ha='center', va='center', fontsize=fs, color=C_ARR, zorder=5,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9))


def main():
    fig, ax = plt.subplots(figsize=(7.6, 8.4))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(2.7, 15)
    ax.axis('off')

    XC = 3.7      # 主列
    XR = 8.0      # 右分支列
    tau1, tau2 = r'$\tau_1$=0.0021', r'$\tau_2$=0.1777'

    # --- 主列 ---
    box(ax, XC, 14.3, 3.0, 0.86, '开始', C_TERM_F, C_TERM_E, bold=True, r=0.4)
    box(ax, XC, 13.1, 4.4, 0.86, '部署方仅持有\n理论标定参数', C_PROC_F, C_PROC_E)
    box(ax, XC, 11.8, 5.6, 1.0, '标定窗口内轮询采样，\n计算 g = max$_a$ g$_a$', C_PROC_F, C_PROC_E)
    diamond(ax, XC, 10.3, 4.1, 1.5, 'g < %s ?\n(%s)' % (r'$\tau_1$', tau1))
    diamond(ax, XC, 8.1, 4.1, 1.5, 'g < %s ?\n(%s)' % (r'$\tau_2$', tau2))
    box(ax, XC, 6.0, 4.2, 0.95, '噪声参数失准：\n触发在线学习（LinUCB 等）',
        C_LEARN_F, C_LEARN_E)

    # --- 右分支（框右缘 9.5，与汇入线 XJ=10.15 保持 0.65 间隙） ---
    box(ax, XR, 10.3, 2.7, 0.8, '标定可信', C_PROC_F, C_PROC_E)
    box(ax, XR, 9.05, 3.0, 0.95, '直接按机制地图\n闭式查表部署', C_PROC_F, C_PROC_E)
    box(ax, XR, 7.9, 2.7, 0.8, '通信类失配', C_PROC_F, C_PROC_E)
    box(ax, XR, 6.5, 3.0, 1.1, '一次性工程校准\n后重新查表部署', C_PROC_F, C_PROC_E)

    # --- 结束 ---
    box(ax, XC, 4.3, 3.0, 0.86, '结束', C_TERM_F, C_TERM_E, bold=True, r=0.4)

    # --- 主列箭头 ---
    arrow(ax, (XC, 13.87), (XC, 13.53))
    arrow(ax, (XC, 12.67), (XC, 12.30))
    arrow(ax, (XC, 11.30), (XC, 11.05))
    arrow(ax, (XC, 9.55), (XC, 8.85), label='否', dx=-0.30)
    arrow(ax, (XC, 7.35), (XC, 6.48), label='否', dx=-0.30)
    arrow(ax, (XC, 5.53), (XC, 4.73))

    # --- 判定「是」分支 ---
    arrow(ax, (XC + 2.05, 10.3), (XR - 1.35, 10.3), label='是', dy=0.30)
    arrow(ax, (XR, 9.90), (XR, 9.53))
    arrow(ax, (XC + 2.05, 8.1), (XR - 1.35, 7.95), label='是', dy=0.30)
    arrow(ax, (XR, 8.575), (XR, 8.30))
    arrow(ax, (XR, 7.50), (XR, 7.05))

    # --- 右分支汇入结束（右列 -> 结束右缘） ---
    XJ = 10.15
    ax.plot([XR + 0.1, XJ], [9.05, 9.05], color=C_ARR, lw=1.3, zorder=2)
    ax.plot([XR + 0.1, XJ], [6.5, 6.5], color=C_ARR, lw=1.3, zorder=2)
    ax.plot([XJ, XJ], [9.05, 4.3], color=C_ARR, lw=1.3, zorder=2)
    ax.add_patch(FancyArrowPatch((XJ, 4.3), (XC + 1.55, 4.3), arrowstyle='-|>',
                                 mutation_scale=14, linewidth=1.3, color=C_ARR,
                                 zorder=2, shrinkA=0, shrinkB=0))

    fig.subplots_adjust(left=0.02, right=0.985, top=0.99, bottom=0.01)
    out = os.path.join(PHOTO_DIR, '47_deployment_flowchart.png')
    fig.savefig(out, dpi=300, facecolor='white')
    plt.close(fig)
    print('已保存:', out)


if __name__ == '__main__':
    main()
