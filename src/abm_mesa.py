"""
abm_mesa.py - ĐỀ TÀI 2 (Mesa 3.x): Mô phỏng tiến hóa PHÂN PHỐI QUYỀN LỰC qua 1000 VÒNG BỎ PHIẾU
trong DAO dùng ủy quyền lỏng (liquid democracy). Viết theo phong cách các file mẫu của thầy (MesaBasic).

Ba nhóm chiến lược (khớp với hệ Replicator Dynamics trong model.py):
    A = Active voter           (cử tri tích cực, tự bỏ phiếu, tốn chi phí c_v)
    D = Delegating free-rider  (ủy quyền rồi "ăn không", chi phí c_d ~ 0)
    C = Colluding attacker     (nhóm thông đồng, cố chiếm quỹ DAO)

Cấu trúc theo Mesa:
  - mesa.Agent  : Voter  = 1 thành viên DAO (chiến lược, số token, payoff trung bình trượt).
  - mesa.Model  : DAOModel, 1 BƯỚC (step) = 1 VÒNG BỎ PHIẾU.
  - NetworkGrid : mạng Barabási–Albert dựng bằng NetworkX; mỗi nút của mạng chứa đúng 1 Voter.
  - DataCollector: ghi tỷ lệ chiến lược, xác suất bị chiếm, Gini, Nakamoto, tỷ trọng quyền lực mỗi vòng.

Một vòng (step) gồm các pha:
  1. Pha ủy quyền  : mỗi D chuyển toàn bộ token cho 1 delegate (A hoặc C) trong hàng xóm
                     (xác suất ~ token x sức hút; C có hệ số 1 + kappa).
  2. Pha tổng hợp  : tính quyền lực tấn công / phòng thủ -> P (Tullock) -> bốc thăm DAO bị chiếm.
  3. Pha payoff    : mỗi Voter nhận payoff (cùng công thức với mô hình ODE), cập nhật EMA.
  4. Pha chọn      : mỗi Voter chọn chiến lược mới (bắt chước hàng xóm theo luật Fermi + đột biến),
                     chưa commit để mọi người cùng dựa trên chiến lược CŨ.
  5. Pha commit    : đồng loạt đổi sang chiến lược mới.

Kết quả: fig2_abm_chien_luoc.png, fig3_abm_quyen_luc.png, abm_summary.txt (trong thư mục results/).
Yêu cầu: mesa>=3, networkx, numpy, matplotlib.   Chạy: python abm_mesa.py
"""
import os, pickle
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mesa
from mesa.space import NetworkGrid

from model import Params, summarize

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, "abm_cache.pkl")
A, D, C = 0, 1, 2


# ============================================================================
# PHẦN 1: HÀM ĐO PHÂN PHỐI QUYỀN LỰC
# ============================================================================
def gini(v):
    """Hệ số Gini của phân phối quyền lực (0 = đều, 1 = một người nắm hết)."""
    v = np.sort(np.asarray(v, float)); n = len(v)
    if v.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum()))


def nakamoto(power):
    """Hệ số Nakamoto: số nút ít nhất cần liên minh để nắm > 50% quyền lực."""
    s = np.sort(power)[::-1]; tot = s.sum()
    return int(np.searchsorted(np.cumsum(s), 0.5 * tot) + 1) if tot > 0 else 0


# ============================================================================
# PHẦN 2: TÁC NHÂN (AGENT) — MỖI VOTER LÀ MỘT THÀNH VIÊN DAO
# ============================================================================
class Voter(mesa.Agent):
    def __init__(self, model, tokens, strategy):
        super().__init__(model)     # Mesa 3.x: tự cấp unique_id và thêm vào model.agents
        self.tokens = tokens
        self.strategy = strategy
        self.next_strategy = strategy
        self.fitness = 0.0          # payoff trung bình trượt (EMA)
        self.power = 0.0            # quyền lực biểu quyết của vòng này (gồm phiếu được ủy quyền)
        self.nbrs = []              # danh sách AGENT hàng xóm (gán sau khi đặt lên mạng)

    # ---- pha 1: ủy quyền
    def delegate(self):
        m = self.model
        if self.strategy != D:
            return
        if self.nbrs:
            w = np.array([m.attract(v) for v in self.nbrs])
            if w.sum() > 0:
                target = self.nbrs[m.rng.choice(len(self.nbrs), p=w / w.sum())]
            else:
                target = m.global_delegate()
        else:
            target = m.global_delegate()
        if target is None:
            return                  # không còn delegate nào: phiếu bị bỏ
        target.power += self.tokens
        m.deleg_tot += self.tokens
        if target.strategy == C:
            m.deleg_to_C += self.tokens

    # ---- pha 3: payoff (cùng công thức với model.payoffs)
    def get_payoff(self):
        m, p, cap = self.model, self.model.p, self.model.captured
        if self.strategy == A:
            pay = p.V * (1 - cap) - p.c_v + p.r
        elif self.strategy == D:
            pay = p.V * (1 - cap) - p.c_d
        else:
            pay = p.R * cap * (1 - m.xC) / (m.xC + p.n0) - p.c_c - p.s * (1 - cap)
        self.fitness = m.memory * self.fitness + (1 - m.memory) * pay

    # ---- pha 4: chọn chiến lược mới (chưa commit)
    def choose(self):
        m = self.model
        self.next_strategy = self.strategy
        if m.rng.random() < m.mu:                         # đột biến
            self.next_strategy = int(m.rng.integers(3))
            return
        if not self.nbrs:
            return
        other = self.nbrs[m.rng.integers(len(self.nbrs))]
        if other.strategy != self.strategy:
            prob = 1 / (1 + np.exp(-m.beta * (other.fitness - self.fitness)))   # luật Fermi
            if m.rng.random() < prob:
                self.next_strategy = other.strategy

    # ---- pha 5: commit
    def commit(self):
        self.strategy = self.next_strategy


# ============================================================================
# PHẦN 3: MÔ HÌNH (MODEL) — MỘT BƯỚC = MỘT VÒNG BỎ PHIẾU
# ============================================================================
class DAOModel(mesa.Model):
    def __init__(self, p: Params, N=400, x0=(0.30, 0.55, 0.15), beta=2.0, mu=0.004,
                 memory=0.9, m_ba=3, sigma_tok=1.0, seed=0):
        super().__init__(rng=seed)
        self.p, self.beta, self.mu, self.memory = p, beta, mu, memory
        self.G = nx.barabasi_albert_graph(N, m_ba, seed=seed)       # mạng vô tỉ lệ -> có "hub"/cá mập
        self.grid = NetworkGrid(self.G)

        tokens = self.rng.lognormal(0, sigma_tok, N); tokens /= tokens.mean()   # token lệch -> có "cá mập"
        strat = self.rng.choice(3, size=N, p=np.array(x0) / np.sum(x0))
        for node_id in self.G.nodes():
            v = Voter(self, tokens[node_id], int(strat[node_id]))
            self.grid.place_agent(v, node_id)
        for v in self.agents:                                        # gắn danh sách hàng xóm (agent) một lần
            nb = self.grid.get_neighbors(v.pos, include_center=False)
            v.nbrs = [x if isinstance(x, mesa.Agent) else self.grid.get_cell_list_contents([x])[0] for x in nb]

        # biến trạng thái của vòng hiện tại
        self.captured = 0.0; self.xC = 0.0
        self.deleg_tot = 0.0; self.deleg_to_C = 0.0
        self.pw_A = 0.0; self.pw_C = 0.0
        self.gini_t = 0.0; self.nak_t = 0

        self.datacollector = mesa.DataCollector(model_reporters={
            "x_A": lambda m: m.frac(A), "x_D": lambda m: m.frac(D), "x_C": lambda m: m.frac(C),
            "capture": lambda m: m.captured,
            "gini": lambda m: m.gini_t, "nakamoto": lambda m: m.nak_t,
            "delegated_to_C": lambda m: m.deleg_to_C / m.deleg_tot if m.deleg_tot > 0 else 0.0,
            "power_A": lambda m: m.pw_A, "power_C": lambda m: m.pw_C,
        })

    # ---- tiện ích
    def frac(self, s):
        return sum(v.strategy == s for v in self.agents) / len(self.agents)

    def attract(self, v):
        """Sức hút ủy quyền của một hàng xóm: token x (1 nếu A, 1+kappa nếu C, 0 nếu D)."""
        return v.tokens * (1.0 if v.strategy == A else (1 + self.p.kappa) if v.strategy == C else 0.0)

    def global_delegate(self):
        """Không có hàng xóm A/C: chọn delegate trong toàn mạng theo cùng trọng số."""
        agents = list(self.agents)
        w = np.array([self.attract(v) for v in agents])
        if w.sum() <= 0:
            return None
        return agents[self.rng.choice(len(agents), p=w / w.sum())]

    # ---- 1 vòng bỏ phiếu
    def step(self):
        p = self.p
        for v in self.agents:                                   # khởi tạo quyền lực: D không tự dùng token
            v.power = 0.0 if v.strategy == D else v.tokens
        self.deleg_tot = self.deleg_to_C = 0.0
        self.agents.shuffle_do("delegate")                      # pha 1: ủy quyền
        # pha 2: tấn công / phòng thủ -> xác suất bị chiếm
        attack = sum(v.power for v in self.agents if v.strategy == C)
        power_A = sum(v.power for v in self.agents if v.strategy == A)
        P = attack / (attack + p.theta * power_A + 1e-12)
        self.captured = float(self.rng.random() < P)
        tot = sum(v.power for v in self.agents) + 1e-12
        self.pw_A = power_A / tot; self.pw_C = attack / tot
        powers = np.array([v.power for v in self.agents])
        pos = powers[powers > 0]
        self.gini_t = gini(pos) if len(pos) else 1.0
        self.nak_t = nakamoto(powers)
        self.xC = self.frac(C)
        self.agents.do("get_payoff")                            # pha 3: payoff
        self.agents.shuffle_do("choose")                        # pha 4: chọn chiến lược mới
        self.agents.do("commit")                                # pha 5: commit
        self.datacollector.collect(self)


# ============================================================================
# PHẦN 4: CHẠY MÔ PHỎNG
# ============================================================================
SCEN = {"Không thưởng (r = 0)": 0.0, "Có thưởng (r = 2.0)": 2.0}


def run_mesa(p: Params, rounds=1000, seed=0, **kw):
    model = DAOModel(p, seed=seed, **kw)
    for _ in range(rounds):
        model.step()
    df = model.datacollector.get_model_vars_dataframe()
    return {"x": df[["x_A", "x_D", "x_C"]].to_numpy(), "capture": df["capture"].to_numpy(),
            "gini": df["gini"].to_numpy(), "nakamoto": df["nakamoto"].to_numpy(),
            "delegated_to_C": df["delegated_to_C"].to_numpy(),
            "power_A": df["power_A"].to_numpy(), "power_C": df["power_C"].to_numpy()}


def get_runs(seeds=5, rounds=1000, use_cache=True):
    """Chạy ABM (có cache để vẽ lại nhanh)."""
    if use_cache and os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    res = {}
    for name, r in SCEN.items():
        res[name] = []
        for s in range(seeds):
            res[name].append(run_mesa(Params(r=r), rounds=rounds, seed=s))
            print(f"  {name} seed {s}: x_cuoi = {np.round(res[name][-1]['x'][-1], 2)}", flush=True)
    pickle.dump(res, open(CACHE, "wb"))
    return res


# ============================================================================
# PHẦN 5: VẼ HÌNH (đúng 2 hình: fig2 chiến lược, fig3 quyền lực) + BẢNG TÓM TẮT
# ============================================================================
GREEN, YELLOW, RED, PURPLE = "#2a9d8f", "#f4a261", "#e63946", "#6a4c93"
COLORS = [GREEN, YELLOW, RED]
LABELS = ["A - Cử tri tích cực", "D - Ủy quyền ăn không", "C - Thông đồng trục lợi"]


def smooth(v, w=25):
    return np.convolve(np.pad(v, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")


def ess_of(p):
    for x, lab, *_ in summarize(p):
        if lab.startswith("ESS"):
            return x
    return None


def fig_strategies(res, rounds=1000):
    """HÌNH 2: tỷ lệ 3 chiến lược qua 1000 vòng (ABM Mesa) so với ESS của mô hình ODE."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, (name, runs), r in zip(axs, res.items(), SCEN.values()):
        X = np.array([rr["x"] for rr in runs]) * 100
        m, sd = X.mean(0), X.std(0)
        ess = ess_of(Params(r=r))
        for i in range(3):
            ax.plot(smooth(m[:, i]), color=COLORS[i], lw=2.5)
            ax.fill_between(range(rounds), smooth(m[:, i] - sd[:, i]).clip(0),
                            smooth(m[:, i] + sd[:, i]).clip(max=100), color=COLORS[i], alpha=0.18)
            if ess is not None:
                ax.hlines(ess[i] * 100, 0, rounds, color=COLORS[i], ls="--", lw=1.5)
        ax.set_title(f"{name}")
        ax.set_xlabel("Vòng bỏ phiếu"); ax.set_xlim(0, rounds); ax.set_ylim(-2, 102); ax.grid(alpha=0.3)
    axs[0].set_ylabel("% thành viên DAO")
    h = [plt.Line2D([], [], color=c, lw=4) for c in COLORS] + \
        [plt.Line2D([], [], color="gray", lw=2.5), plt.Line2D([], [], color="gray", lw=1.5, ls="--")]
    fig.legend(h, LABELS + ["ABM Mesa (TB các lần chạy, vùng mờ = độ lệch chuẩn)", "ESS theo mô hình ODE"],
               loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.suptitle("Tiến hóa chiến lược qua 1000 vòng bỏ phiếu: ABM Mesa bám sát ESS của Replicator", fontweight="bold")
    fig.tight_layout(rect=[0, 0.13, 1, 0.95])
    fig.savefig(os.path.join(OUT, "fig2_abm_chien_luoc.png"), dpi=150); plt.close(fig)


def fig_power(res, rounds=1000):
    """HÌNH 3: tiến hóa PHÂN PHỐI QUYỀN LỰC biểu quyết qua 1000 vòng."""
    fig, axs = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    NK_MAX = 80                                      # dùng chung thang Nakamoto cho cả hai kịch bản
    for col, (name, runs) in enumerate(res.items()):
        # Vòng mà mọi thành viên đều ủy quyền (x_D = 100%) thì không ai giữ phiếu -> tổng quyền lực = 0,
        # các tỷ trọng/Gini/Nakamoto không xác định: đánh dấu NaN và bỏ qua khi lấy trung bình.
        def stack(key):
            out = []
            for r in runs:
                v = np.array(r[key], float)
                v[(r["power_A"] + r["power_C"]) < 0.5] = np.nan
                out.append(v)
            return np.nanmean(out, 0)
        pa, pc = smooth(stack("power_A"), 25) * 100, smooth(stack("power_C"), 25) * 100
        ax = axs[0, col]
        ax.stackplot(range(rounds), pa, pc, colors=[GREEN, RED], alpha=0.85)
        ax.set_ylim(0, 100); ax.set_title(f"{name}\nQuyền lực biểu quyết thuộc về ai?")
        ax.set_ylabel("% quyền lực biểu quyết"); ax.grid(alpha=0.3)
        ax = axs[1, col]
        g, nk = smooth(stack("gini"), 25), smooth(stack("nakamoto"), 25)
        ax.plot(g, color=PURPLE, lw=2.5); ax.set_ylim(0, 1); ax.set_ylabel("Gini quyền lực", color=PURPLE)
        ax.tick_params(axis="y", colors=PURPLE); ax.grid(alpha=0.3); ax.set_xlabel("Vòng bỏ phiếu"); ax.set_xlim(0, rounds)
        ax2 = ax.twinx(); ax2.plot(nk, color="#264653", lw=2.5, ls="--")
        ax2.set_ylabel("Hệ số Nakamoto (số nút nắm >50%)", color="#264653"); ax2.tick_params(axis="y", colors="#264653")
        ax2.set_ylim(0, NK_MAX)
    h = [plt.Rectangle((0, 0), 1, 1, color=GREEN), plt.Rectangle((0, 0), 1, 1, color=RED)]
    fig.legend(h, ["Phe cử tri tích cực (kể cả phiếu được ủy quyền)", "Phe thông đồng (kể cả phiếu được ủy quyền)"],
               loc="lower center", ncol=2, frameon=False, fontsize=11)
    fig.suptitle("Tiến hóa phân phối quyền lực qua 1000 vòng bỏ phiếu (ABM Mesa)", fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(os.path.join(OUT, "fig3_abm_quyen_luc.png"), dpi=150); plt.close(fig)


def summary_table(res):
    lines = ["Kịch bản | x_A | x_D | x_C | P(bị chiếm) 200 vòng cuối | Gini | Nakamoto | %quyền lực phe C"]
    for name, runs in res.items():
        L = slice(-200, None)
        xs = np.mean([r["x"][L].mean(0) for r in runs], 0)
        cap = np.mean([r["capture"][L].mean() for r in runs])
        gi = np.mean([r["gini"][L].mean() for r in runs])
        nk = np.mean([r["nakamoto"][L].mean() for r in runs])
        pc = np.mean([r["power_C"][L].mean() for r in runs])
        lines.append(f"{name} | {xs[0]:.3f} | {xs[1]:.3f} | {xs[2]:.3f} | {cap:.3f} | {gi:.3f} | {nk:.1f} | {pc:.3f}")
    s = "\n".join(lines); print(s)
    open(os.path.join(OUT, "abm_summary.txt"), "w", encoding="utf-8").write(s)


def main(seeds=5, rounds=1000, use_cache=True):
    res = get_runs(seeds, rounds, use_cache)
    fig_strategies(res, rounds); fig_power(res, rounds); summary_table(res)
    print("-> fig2_abm_chien_luoc.png, fig3_abm_quyen_luc.png, abm_summary.txt")


if __name__ == "__main__":
    main(use_cache=False)
