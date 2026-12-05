import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

C_KM_S = 299792.458  # Kecepatan cahaya (km/s)


def load_mcmc_params(result_path: Path) -> tuple[float, float, float]:
    """Ambil nilai median H0, Omega_m, dan M_B dari output MCMC."""
    text = result_path.read_text(encoding="utf-8")
    h0 = float(re.search(r"H0\s*=\s*([-+]?\d*\.\d+)", text).group(1))
    om = float(re.search(r"Omega_m\s*=\s*([-+]?\d*\.\d+)", text).group(1))
    mb = float(re.search(r"M_B\s*=\s*([-+]?\d*\.\d+)", text).group(1))
    return h0, om, mb


def lcdm_mu(z_hd: np.ndarray, z_hel: np.ndarray, h0: float, omega_m: float) -> np.ndarray:
    """Hitung modulus jarak teoretis Lambda-CDM datar."""
    z_int = np.linspace(0.0, max(z_hd.max(), 2.5) * 1.05, 2500)
    e_inv = 1.0 / np.sqrt(omega_m * (1.0 + z_int) ** 3 + (1.0 - omega_m))
    chi = cumulative_trapezoid(e_inv, z_int, initial=0.0)
    d_c = np.interp(z_hd, z_int, chi) * (C_KM_S / h0)
    d_l = (1.0 + z_hel) * d_c
    return 5.0 * np.log10(d_l) + 25.0


if __name__ == "__main__":
    out_dir = Path("outputs")
    h0_mcmc, om_mcmc, mb_mcmc = load_mcmc_params(out_dir / "mcmc_results.txt")

    # 1. Muat data Hubble-flow (IS_CALIBRATOR == 0)
    df = pd.read_csv("data/Pantheon+SH0ES.dat", sep=r"\s+")
    hf = df[df["IS_CALIBRATOR"] == 0].copy().reset_index(drop=True)

    z_hd = hf["zHD"].to_numpy()
    z_hel = hf["zHEL"].to_numpy()
    mu_obs = hf["m_b_corr"].to_numpy() - mb_mcmc
    mu_err = hf["MU_SH0ES_ERR_DIAG"].to_numpy()
    X = np.log10(z_hd).reshape(-1, 1)

    # 2. Validasi silang 5-fold untuk komparasi objektif
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_lcdm = lcdm_mu(z_hd, z_hel, h0_mcmc, om_mcmc)
    oof_gpr = np.zeros_like(mu_obs)
    oof_xgb = np.zeros_like(mu_obs)

    kernel = ConstantKernel(100.0, (1e-2, 1e4)) * RBF(length_scale=0.5, length_scale_bounds=(1e-2, 5.0))

    for train_idx, val_idx in kf.split(X):
        X_tr, y_tr, err_tr = X[train_idx], mu_obs[train_idx], mu_err[train_idx]
        X_va = X[val_idx]

        gpr = GaussianProcessRegressor(
            kernel=kernel,
            alpha=err_tr ** 2,
            n_restarts_optimizer=2,
            random_state=42,
        )
        gpr.fit(X_tr, y_tr)
        oof_gpr[val_idx] = gpr.predict(X_va)

        xgb = XGBRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
        xgb.fit(X_tr, y_tr, sample_weight=1.0 / (err_tr ** 2))
        oof_xgb[val_idx] = xgb.predict(X_va)

    # 3. Hitung metrik evaluasi (RMSE, MAE, Chi2 diagonal)
    metrics_lines = [
        f"Komparasi Model Ekspansi Kosmik (N = {len(mu_obs)} Hubble-Flow SNe Ia)",
        f"Parameter Acuan MCMC: H0 = {h0_mcmc:.3f}, Omega_m = {om_mcmc:.3f}, M_B = {mb_mcmc:.3f}",
        "-" * 68,
    ]
    for name, pred in [("Bayesian Lambda-CDM", oof_lcdm), ("Gaussian Process (GPR)", oof_gpr), ("XGBoost Regressor", oof_xgb)]:
        rmse = np.sqrt(mean_squared_error(mu_obs, pred))
        mae = mean_absolute_error(mu_obs, pred)
        chi2_diag = np.sum(((mu_obs - pred) / mu_err) ** 2)
        metrics_lines.append(f"{name:24s} | RMSE: {rmse:.4f} mag | MAE: {mae:.4f} mag | Chi2_diag: {chi2_diag:.2f}")

    report = "\n".join(metrics_lines)
    print("\n" + report)
    (out_dir / "model_metrics.txt").write_text(report, encoding="utf-8")

    # 4. Fit penuh pada grid halus untuk visualisasi kurva dan residual
    z_grid = np.logspace(np.log10(z_hd.min()), np.log10(z_hd.max()), 300)
    X_grid = np.log10(z_grid).reshape(-1, 1)

    mu_grid_lcdm = lcdm_mu(z_grid, z_grid, h0_mcmc, om_mcmc)

    gpr_full = GaussianProcessRegressor(kernel=kernel, alpha=mu_err ** 2, n_restarts_optimizer=3, random_state=42)
    gpr_full.fit(X, mu_obs)
    mu_grid_gpr, std_grid_gpr = gpr_full.predict(X_grid, return_std=True)

    xgb_full = XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
    xgb_full.fit(X, mu_obs, sample_weight=1.0 / (mu_err ** 2))
    mu_grid_xgb = xgb_full.predict(X_grid)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )

    ax1.errorbar(z_hd, mu_obs, yerr=mu_err, fmt=".", color="#718096", ecolor="#cbd5e0", alpha=0.45, markersize=3, label="Pantheon+ Hubble Flow")
    ax1.plot(z_grid, mu_grid_lcdm, color="#1a202c", lw=2, label=rf"MCMC $\Lambda$CDM ($H_0={h0_mcmc:.2f}, \Omega_m={om_mcmc:.3f}$)")
    ax1.plot(z_grid, mu_grid_gpr, color="#2b6cb0", lw=2, ls="--", label="Gaussian Process (GPR)")
    ax1.fill_between(z_grid, mu_grid_gpr - std_grid_gpr, mu_grid_gpr + std_grid_gpr, color="#2b6cb0", alpha=0.2)
    ax1.plot(z_grid, mu_grid_xgb, color="#c53030", lw=1.8, ls=":", label="XGBoost Regressor")
    ax1.set_ylabel(r"Modulus Jarak $\mu$ (mag)")
    ax1.set_title("Rekonstruksi Ekspansi Kosmik: Bayesian $\Lambda$CDM vs Machine Learning")
    ax1.legend()
    ax1.grid(True, which="both", ls=":", alpha=0.5)

    res_obs = mu_obs - oof_lcdm
    ax2.errorbar(z_hd, res_obs, yerr=mu_err, fmt=".", color="#718096", ecolor="#cbd5e0", alpha=0.35, markersize=3)
    ax2.axhline(0.0, color="#1a202c", lw=1.5)
    ax2.plot(z_grid, mu_grid_gpr - mu_grid_lcdm, color="#2b6cb0", lw=2, ls="--", label="GPR - $\Lambda$CDM")
    ax2.fill_between(
        z_grid,
        (mu_grid_gpr - std_grid_gpr) - mu_grid_lcdm,
        (mu_grid_gpr + std_grid_gpr) - mu_grid_lcdm,
        color="#2b6cb0",
        alpha=0.2,
    )
    ax2.plot(z_grid, mu_grid_xgb - mu_grid_lcdm, color="#c53030", lw=1.8, ls=":", label="XGBoost - $\Lambda$CDM")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.6, 0.6)
    ax2.set_xlabel(r"Redshift CMB ($z_{HD}$)")
    ax2.set_ylabel(r"Residual $\Delta\mu$ (mag)")
    ax2.legend(loc="upper left")
    ax2.grid(True, which="both", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_dir / "ml_comparison.png", dpi=200)
    print("Grafik komparasi tersimpan di outputs/ml_comparison.png")