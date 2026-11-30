"""Chạy toàn bộ Đề tài 2: ODE + ESS (1 hình), ABM Mesa 1000 vòng (2 hình)."""
import analysis_ode, abm_mesa

if __name__ == "__main__":
    print(">>> Phần 1: Replicator Dynamics + ESS");  analysis_ode.main()
    print(">>> Phần 2: ABM Mesa 1000 vòng");          abm_mesa.main(use_cache=False)
