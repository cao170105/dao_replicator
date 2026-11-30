# BTL Tiền số & Blockchain – Đề tài 2
**Động lực học tiến hóa của sự thờ ơ cử tri và thông đồng trong quản trị DAO sử dụng ủy quyền lỏng**
(Evolutionary Dynamics of Voter Apathy and Collusion in Liquid Democracy DAO Governance)

## Yêu cầu của thầy (Đề tài 2) -> phần tương ứng
| Yêu cầu | Thực hiện | Kết quả |
|---|---|---|
| Hệ phương trình vi phân Replicator Dynamics, 3 nhóm (Active / Delegating free-rider / Colluding attacker) | `src/model.py` | công thức dx_i/dt = x_i(pi_i - pi_bar) |
| Phân tích điều kiện hội tụ về ESS | `src/analysis_ode.py` | `fig1_ode_ess.png` (3 biểu đồ đường), `equilibria.txt` |
| Mô phỏng tiến hóa phân phối quyền lực qua 1000 vòng (Mesa 3.x, mạng dựng bằng NetworkX) | `src/abm_mesa.py` | `fig2_abm_chien_luoc.png`, `fig3_abm_quyen_luc.png`, `abm_summary.txt` |

## Cấu trúc
```
src/model.py          Mô hình: payoff, replicator, tìm điểm cân bằng, phân loại ESS (Jacobian)
src/analysis_ode.py   Biểu đồ đường tiến hóa theo thời gian + ngưỡng r* -> 1 hình (fig1) + bảng ESS
src/abm_mesa.py       ABM MESA 3.x 1000 vòng (Agent/Model/NetworkGrid/DataCollector, theo phong cách MesaBasic của thầy) -> 2 hình (fig2, fig3) + bảng tóm tắt
src/run_all.py        Chạy tất cả (3 hình: fig1, fig2, fig3)
contracts/LiquidDAO.sol  Smart contract (thưởng tham gia + trần quyền lực)
results/              3 hình + equilibria.txt + abm_summary.txt + bifurcation_r.csv
```
## Chạy
```
pip install -r requirements.txt
cd src
python run_all.py        # ~3-5 phút (ABM chạy lại từ đầu)
python analysis_ode.py   # chỉ phần ODE (nhanh)
python abm_mesa.py       # chỉ phần ABM Mesa -> fig2, fig3, abm_summary.txt
```
## Mô hình (tóm tắt)
Quần thể x = (x_A, x_D, x_C): Active voter, Delegating free-rider, Colluding attacker.

- Sức mạnh tấn công = x_C + x_D(1-q); phòng thủ = θ(x_A + x_D q); q = x_A / (x_A + (1+κ) x_C) là xác suất phiếu ủy quyền rơi vào delegate trung thực.
- P_cap = tấn công / (tấn công + phòng thủ)  (hàm thắng Tullock).
- π_A = V(1-P) - c_v + r;  π_D = V(1-P) - c_d;  π_C = R·P·(1-x_C)/(x_C+n0) - c_c - s(1-P)
- Replicator: dx_i/dt = x_i (π_i - π̄).

## Kết quả chính
1. **r < r\* = c_v - c_d**: π_D - π_A = (c_v - c_d) - r > 0 với mọi x → D thống trị chặt A (nghịch lý thờ ơ). ESS duy nhất là biên D–C (x_A=0, x_D≈0.28, x_C≈0.72), DAO bị chiếm (P_cap≈1).
2. **r > r\***: đỉnh A (toàn Active) trở thành ESS, P_cap = 0.
3. ABM 1000 vòng khớp ODE: r=0 → x≈(0.01, 0.28, 0.71), tỷ lệ bị chiếm ≈99%, phe C nắm ≈99% quyền lực biểu quyết; r=2 → x≈(0.98, 0.02, 0), bị chiếm ≈0.4%.

## Blockchain
Mô phỏng tiến hóa chạy **off-chain** (tốn tính toán, không cần đồng thuận). Chỉ cơ chế quản trị rút ra từ mô hình
(thưởng r, trần quyền lực, chặn ủy quyền bắc cầu) được triển khai on-chain ở `LiquidDAO.sol` (kiến trúc hybrid).
