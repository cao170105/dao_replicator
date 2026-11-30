"""
analysis_ode.py - Phân tích Replicator Dynamics + điều kiện ESS.
Sinh ra: equilibria.txt (bảng điểm cân bằng, phân loại ESS), bifurcation_r.csv và 1 hình fig1_ode_ess.png
gồm 3 biểu đồ đường: (a) r = 0, (b) r = 2 theo thời gian, (c) kết quả ESS theo r.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import Params, summarize, integrate

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
GREEN, YELLOW, RED = "#2a9d8f", "#f4a261", "#e63946"
COLORS = [GREEN, YELLOW, RED]
LABELS = ["A - Cử tri tích cực", "D - Ủy quyền ăn không", "C - Thông đồng trục lợi"]
X0 = (0.2, 0.3, 0.5)              # điểm xuất phát: kẻ thông đồng đông ngay từ đầu (50%)


def long_run(p, x0=X0, T=1500, dt=0.1):
    """Trạng thái cuối của replicator từ điểm xuất phát x0."""
    return integrate(x0, p, T=T, dt=dt)[1][-1]


def fig_ode(base: Params, reward: Params):
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2))
    # (a), (b): tiến hóa theo thời gian
    for ax, p, tag in [(axs[0], base, "(a)"), (axs[1], reward, "(b)")]:
        t, tr = integrate(X0, p, T=60, dt=0.05)
        for i in range(3):
            ax.plot(t, tr[:, i] * 100, color=COLORS[i], lw=3)
            ax.text(t[-1] + 1, tr[-1, i] * 100, f"{tr[-1, i] * 100:.0f}%", color=COLORS[i],
                    fontweight="bold", va="center")
        ax.set_xlim(0, 68); ax.set_ylim(-2, 102); ax.grid(alpha=0.3)
        ax.set_xlabel("Thời gian t"); ax.set_ylabel("% thành viên DAO")
        kq = "kẻ thông đồng thắng" if p.r < p.c_v - p.c_d else "cử tri tích cực thắng"
        ax.set_title(f"{tag} Thưởng r = {p.r}  →  {kq}")
    # (c): kết quả ESS theo r
    rs = np.linspace(0, 2.4, 25)
    fin = np.array([long_run(base.with_(r=r)) for r in rs]) * 100
    rstar = base.c_v - base.c_d
    axs[2].axvspan(0, rstar, color=RED, alpha=0.08); axs[2].axvspan(rstar, rs.max(), color=GREEN, alpha=0.08)
    for i in range(3):
        axs[2].plot(rs, fin[:, i], "-o", ms=4, lw=2.5, color=COLORS[i])
    axs[2].axvline(rstar, color="k", ls="--", lw=1.5)
    axs[2].text(rstar - 0.05, 92, f"ngưỡng r* = c_v − c_d = {rstar:.1f}", ha="right", va="center", fontsize=11, fontweight="bold")
    axs[2].set_xlim(0, rs.max()); axs[2].set_ylim(-2, 102); axs[2].grid(alpha=0.3)
    axs[2].set_xlabel("Mức thưởng tham gia r"); axs[2].set_ylabel("% thành viên khi hội tụ (ESS)")
    axs[2].set_title("(c) Kết quả cuối (ESS) theo mức thưởng r")
    h = [plt.Line2D([], [], color=c, lw=4) for c in COLORS]
    fig.legend(h, LABELS, loc="lower center", ncol=3, frameon=False, fontsize=12)
    fig.suptitle("Replicator Dynamics 3 chiến lược: tiến hóa theo thời gian và điều kiện ESS", fontweight="bold")
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(os.path.join(OUT, "fig1_ode_ess.png"), dpi=150); plt.close(fig)
    np.savetxt(os.path.join(OUT, "bifurcation_r.csv"), np.c_[rs, fin / 100], delimiter=",",
               header="r,xA,xD,xC", comments="")


def equilibria_table(p: Params, tag):
    lines = [f"=== Điểm cân bằng ({tag}) ==="]
    lines.append(f"{'x_A':>7} {'x_D':>7} {'x_C':>7} | {'P_cap':>6} | {'eig1':>8} {'eig2':>8} | loại")
    for x, lab, ev, P, pi in summarize(p):
        e = np.sort(ev.real)
        lines.append(f"{x[0]:7.3f} {x[1]:7.3f} {x[2]:7.3f} | {P:6.2f} | {e[0]:8.3f} {e[1]:8.3f} | {lab}")
    return "\n".join(lines)


def main():
    base, reward = Params(r=0.0), Params(r=2.0)
    txt = [equilibria_table(base, "r = 0"), "", equilibria_table(reward, "r = 2.0"), "",
           f"Ngưỡng giải tích: r* = c_v - c_d = {base.c_v - base.c_d:.2f}  "
           f"(khi r < r*, D thống trị chặt A: pi_D - pi_A = (c_v - c_d) - r > 0 với mọi x)"]
    s = "\n".join(txt); print(s)
    open(os.path.join(OUT, "equilibria.txt"), "w", encoding="utf-8").write(s)
    fig_ode(base, reward); print("-> fig1_ode_ess.png, equilibria.txt")


if __name__ == "__main__":
    main()
