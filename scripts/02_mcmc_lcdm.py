from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import cho_factor, cho_solve
import emcee
import corner

C_KM_S = 299792.458  # Kecepatan cahaya (km/s)

# 1. Muat katalog observasi dan matriks kovariansi penuh (STAT+SYS)
df = pd.read_csv("data/Pantheon+SH0ES.dat", sep=r"\s+")
with open("data/Pantheon+SH0ES_STAT+SYS.cov", "r", encoding="utf-8") as f:
    n_cov = int(f.readline().strip())
    cov = np.loadtxt(f).reshape((n_cov, n_cov))

z_hd = df["zHD"].to_numpy()
z_hel = df["zHEL"].to_numpy()
m_b_obs = df["m_b_corr"].to_numpy()
ceph_dist = df["CEPH_DIST"].to_numpy()
is_calib = df["IS_CALIBRATOR"].to_numpy() == 1

# Faktorisasi Cholesky untuk inversi matriks kovariansi yang cepat dan stabil
cov_cho = cho_factor(cov)

# Grid redshift tetap untuk integrasi numerik cepat
z_grid = np.linspace(0.0, z_hd.max() * 1.05, 2500)


def model_apparent_magnitude(h0: float, omega_m: float, m_b_abs: float) -> np.ndarray:
    """Hitung prediksi magnitudo tampak m_b pada model Lambda-CDM datar."""
    e_inv = 1.0 / np.sqrt(omega_m * (1.0 + z_grid) ** 3 + (1.0 - omega_m))
    chi_grid = cumulative_trapezoid(e_inv, z_grid, initial=0.0)
    d_c = np.interp(z_hd, z_grid, chi_grid) * (C_KM_S / h0)
    d_l = (1.0 + z_hel) * d_c

    mu_theory = np.empty_like(z_hd)
    # Galaksi kalibrator Cepheid mengunci skala jarak absolut
    mu_theory[is_calib] = ceph_dist[is_calib]
    # Supernova Hubble-flow mengikuti persamaan Friedmann
    mu_theory[~is_calib] = 5.0 * np.log10(d_l[~is_calib]) + 25.0

    return mu_theory + m_b_abs


def log_prior(theta: np.ndarray) -> float:
    h0, omega_m, m_b_abs = theta
    if 50.0 < h0 < 100.0 and 0.05 < omega_m < 0.95 and -21.0 < m_b_abs < -18.0:
        return 0.0
    return -np.inf


def log_likelihood(theta: np.ndarray) -> float:
    h0, omega_m, m_b_abs = theta
    m_b_model = model_apparent_magnitude(h0, omega_m, m_b_abs)
    delta_m = m_b_obs - m_b_model
    chi2 = np.dot(delta_m, cho_solve(cov_cho, delta_m))
    return -0.5 * chi2


def log_probability(theta: np.ndarray) -> float:
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    ndim = 3
    nwalkers = 32
    nsteps = 1500
    burnin = 400

    p0 = np.array([70.0, 0.3, -19.25]) + 1e-2 * rng.standard_normal((nwalkers, ndim))

    print("Menjalankan MCMC Bayesian (32 walkers x 1500 steps)...")
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability)
    sampler.run_mcmc(p0, nsteps, progress=True)

    flat_samples = sampler.get_chain(discard=burnin, flat=True)
    labels = ["H0", "Omega_m", "M_B"]
    summary_lines = ["Hasil Estimasi Parameter Kosmologi (Lambda-CDM Datar):", "-" * 52]

    for i, name in enumerate(labels):
        q16, q50, q84 = np.percentile(flat_samples[:, i], [16, 50, 84])
        err_plus = q84 - q50
        err_minus = q50 - q16
        line = f"{name:8s} = {q50:.4f} (+{err_plus:.4f} / -{err_minus:.4f})"
        summary_lines.append(line)

    chi2_best = -2.0 * log_likelihood(np.median(flat_samples, axis=0))
    dof = len(m_b_obs) - ndim
    summary_lines.append("-" * 52)
    summary_lines.append(f"Chi2 / dof = {chi2_best:.2f} / {dof} ({chi2_best / dof:.4f})")

    report = "\n".join(summary_lines)
    print("\n" + report)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "mcmc_results.txt").write_text(report, encoding="utf-8")

    fig = corner.corner(
        flat_samples,
        labels=[r"$H_0$ [km/s/Mpc]", r"$\Omega_m$", r"$M_B$ [mag]"],
        truths=[73.04, 0.334, -19.253],
        quantiles=[0.16, 0.50, 0.84],
        show_titles=True,
        title_fmt=".3f",
    )
    fig.savefig(out_dir / "mcmc_corner.png", dpi=200, bbox_inches="tight")
    print("Plot posterior tersimpan di outputs/mcmc_corner.png")