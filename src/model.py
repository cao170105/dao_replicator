"""
model.py - Mô hình Replicator Dynamics cho quản trị DAO (liquid democracy)

3 chiến lược:
    A = Active voter           (cử tri tích cực, bỏ phiếu trực tiếp, tốn chi phí c_v)
    D = Delegating free-rider  (ủy quyền rồi "ăn không", chi phí c_d ~ 0)
    C = Colluding attacker     (nhóm thông đồng, cố chiếm quỹ DAO)

Trạng thái: x = (x_A, x_D, x_C), x_i >= 0, tổng = 1 (đơn hình 2 chiều).
"""
from dataclasses import dataclass, replace
import numpy as np

EPS = 1e-12
NAMES = ["A (Active)", "D (Delegator)", "C (Colluder)"]


# ----------------------------------------------------------------------------
# Bộ giải nghiệm phi tuyến bằng numpy thuần (thay scipy.optimize.fsolve)
# -> không cần scipy, tránh lỗi "Application Control policy has blocked this file" trên Windows
# ----------------------------------------------------------------------------
def fsolve(func, x0, full_output=False, xtol=1e-12, maxiter=100, h=1e-7):
    """Newton có giảm bước (backtracking) + Jacobian sai phân hữu hạn.
    Giao diện tương thích với scipy.optimize.fsolve(..., full_output=True):
    trả về (sol, info, ier, msg), ier == 1 nếu hội tụ."""
    x = np.atleast_1d(np.asarray(x0, float)).copy()
    n = x.size

    def F(v):
        return np.atleast_1d(np.asarray(func(v), float))

    fx = F(x)
    ier, msg = 5, "không hội tụ"
    for _ in range(maxiter):
        if np.linalg.norm(fx) < xtol:
            ier, msg = 1, "hội tụ"
            break
        J = np.empty((fx.size, n))
        for j in range(n):
            d = np.zeros(n); d[j] = h
            J[:, j] = (F(x + d) - F(x - d)) / (2 * h)
        try:
            step = np.linalg.solve(J, -fx)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(J, -fx, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            break
        t, nf = 1.0, np.linalg.norm(fx)
        while t > 1e-6:                       # backtracking line search
            xn = x + t * step
            fn = F(xn)
            if np.all(np.isfinite(fn)) and np.linalg.norm(fn) < nf:
                break
            t *= 0.5
        else:
            break
        x, fx = xn, fn
    else:
        if np.linalg.norm(fx) < 1e-8:
            ier, msg = 1, "hội tụ"
    if np.linalg.norm(fx) < 1e-8 and ier != 1:
        ier, msg = 1, "hội tụ"
    return (x, {"fvec": fx}, ier, msg) if full_output else x


@dataclass(frozen=True)
class Params:
    V: float = 10.0      # giá trị hàng hóa công cộng khi DAO được quản trị tốt
    c_v: float = 1.5     # chi phí bỏ phiếu trực tiếp (thời gian, gas, nghiên cứu đề xuất)
    c_d: float = 0.1     # chi phí ủy quyền (rất nhỏ)
    r: float = 0.0       # phần thưởng tham gia (participation reward) cho Active voter
    R: float = 3.0       # giá trị trục lợi tối đa từ treasury (rút từ phần của người không thông đồng)
    c_c: float = 1.0     # chi phí phối hợp thông đồng
    s: float = 2.0       # hình phạt/slash khi tấn công thất bại
    n0: float = 0.2      # hằng số làm mịn: chiến lợi phẩm chia cho (x_C + n0) -> đông kẻ thông đồng thì chia nhỏ
    theta: float = 1.0   # hiệu quả phòng thủ của phiếu trung thực
    kappa: float = 1.0   # sức hút ủy quyền của cá mập (>0: dễ thu hút delegation hơn)

    def with_(self, **kw):
        return replace(self, **kw)


# ----------------------------------------------------------------------------
# Các thành phần cơ bản của mô hình
# ----------------------------------------------------------------------------
def honest_delegate_share(x, p: Params):
    """q = xác suất phiếu ủy quyền rơi vào tay delegate trung thực."""
    xa, xd, xc = x
    return xa / (xa + (1.0 + p.kappa) * xc + EPS)


def capture_prob(x, p: Params):
    """P_cap: xác suất DAO bị chiếm (hàm thắng kiểu Tullock)."""
    xa, xd, xc = x
    q = honest_delegate_share(x, p)
    attack = xc + xd * (1.0 - q)
    defense = p.theta * (xa + xd * q)
    return attack / (attack + defense + EPS)


def payoffs(x, p: Params):
    P = capture_prob(x, p)
    pi_a = p.V * (1 - P) - p.c_v + p.r
    pi_d = p.V * (1 - P) - p.c_d
    loot = p.R * P * (1.0 - x[2]) / (x[2] + p.n0)   # chia chiến lợi phẩm cho các colluder
    pi_c = loot - p.c_c - p.s * (1 - P)
    return np.array([pi_a, pi_d, pi_c])


def replicator(t, x, p: Params):
    """dx_i/dt = x_i (pi_i - pi_bar)."""
    x = np.asarray(x, float)
    pi = payoffs(x, p)
    return x * (pi - x @ pi)


# ----------------------------------------------------------------------------
# Điểm cân bằng + ổn định (ESS qua Jacobian)
# ----------------------------------------------------------------------------
def _jacobian_2d(x, p, h=1e-6):
    """Jacobian của hệ rút gọn (x_A, x_C) với x_D = 1 - x_A - x_C."""
    def f(u):
        xa, xc = u
        full = np.array([xa, 1 - xa - xc, xc])
        d = replicator(0, full, p)
        return np.array([d[0], d[2]])
    u0 = np.array([x[0], x[2]])
    J = np.zeros((2, 2))
    for j in range(2):
        du = np.zeros(2); du[j] = h
        J[:, j] = (f(u0 + du) - f(u0 - du)) / (2 * h)
    return J


def find_equilibria(p: Params, n_starts=60, seed=0):
    """Tìm mọi điểm cân bằng (đỉnh, cạnh, nội điểm) của replicator trên đơn hình."""
    rng = np.random.default_rng(seed)
    found = []

    def add(x):
        x = np.clip(x, 0, 1); x = x / x.sum()
        if not any(np.allclose(x, y, atol=1e-4) for y in found):
            found.append(x)

    for i in range(3):                       # 1) ba đỉnh
        v = np.zeros(3); v[i] = 1; add(v)

    for k in range(3):                       # 2) ba cạnh: x_k = 0, hai payoff còn lại bằng nhau
        i, j = [m for m in range(3) if m != k]
        def g(z, i=i, j=j):
            x = np.zeros(3); x[i] = z[0]; x[j] = 1 - z[0]
            pi = payoffs(x, p); return [pi[i] - pi[j]]
        for z0 in np.linspace(0.02, 0.98, 25):
            sol, info, ier, _ = fsolve(g, [z0], full_output=True)
            if ier == 1 and 1e-6 < sol[0] < 1 - 1e-6 and abs(g(sol)[0]) < 1e-8:
                x = np.zeros(3); x[i] = sol[0]; x[j] = 1 - sol[0]; add(x)

    def g3(z):                               # 3) nội điểm: pi_A = pi_D = pi_C
        x = np.array([z[0], 1 - z[0] - z[1], z[1]])
        pi = payoffs(x, p); return [pi[0] - pi[1], pi[1] - pi[2]]
    for _ in range(n_starts):
        a, c = rng.dirichlet([1, 1, 1])[[0, 2]]
        sol, info, ier, _ = fsolve(g3, [a, c], full_output=True)
        x = np.array([sol[0], 1 - sol[0] - sol[1], sol[1]])
        if ier == 1 and (x > 1e-6).all() and np.abs(g3(sol)).max() < 1e-8:
            add(x)
    return found


def classify(x, p: Params):
    """Phân loại ổn định theo giá trị riêng của Jacobian hệ rút gọn 2D."""
    ev = np.linalg.eigvals(_jacobian_2d(x, p))
    re = ev.real
    if (re < -1e-7).all():
        label = "ESS (ổn định tiệm cận)"
    elif (re > 1e-7).any() and (re < -1e-7).any():
        label = "điểm yên ngựa"
    elif (re > 1e-7).all():
        label = "không ổn định (nguồn)"
    else:
        label = "trung tính / suy biến"
    return label, ev


def summarize(p: Params):
    return [(x, *classify(x, p), capture_prob(x, p), payoffs(x, p)) for x in find_equilibria(p)]


# ----------------------------------------------------------------------------
# Tích phân replicator bảo toàn đơn hình (RK4 + chiếu về đơn hình)
# ----------------------------------------------------------------------------
def integrate(x0, p: Params, T=200.0, dt=0.02):
    n = int(T / dt)
    x = np.asarray(x0, float); x = x / x.sum()
    traj = np.empty((n + 1, 3)); traj[0] = x
    for k in range(n):
        k1 = replicator(0, x, p)
        k2 = replicator(0, x + 0.5 * dt * k1, p)
        k3 = replicator(0, x + 0.5 * dt * k2, p)
        k4 = replicator(0, x + dt * k3, p)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x = np.clip(x, 1e-12, None); x = x / x.sum()   # sàn 1e-12 (đột biến cực nhỏ) tránh kẹt ở biên do underflow
        traj[k + 1] = x
    return np.linspace(0, T, n + 1), traj
