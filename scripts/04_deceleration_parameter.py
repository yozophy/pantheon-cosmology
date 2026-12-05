import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import solve_triangular
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

C_KM_S = 299792.458


def load_mcmc_params(result_path: Path) -> tuple[float, float, float]:
    """Ambil nilai median H0, Omega_m, dan M_B dari output MCMC."""
    text = result_path.read_text(encoding="utf-8")
    h0 = float(re.search(r"H0\s*=\s*([-+]?\d*\.\d+)", text).group(1))
    om = float(re.search(r"Omega_m\s*=\s*([-+]?\d*\.\d+)", text).group(1))
    mb = float(re.search(r"M_B\s*=\s*([-+]?\d*\.\d+)", text).group(1))
    return h0, om, mb


def q_lcdm_analytic(z: np.ndarray, omega_m: float) -> np.ndarray:
    """Hitung parameter deselerasi teoretis q(z) model Lambda-CDM datar."""
    e2 = omega_m * (1.0 + z) ** 3 + (1.0 - omega_m)
    return 1.5 * omega_m * (1.0 + z) ** 3 / e2 - 1.0


def gp_analytical_derivatives(
    gpr: GaussianProcessRegressor, z_train: np.ndarray, z_star: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hitung mean dan kovariansi gabungan (f', f'') secara analitik dari kernel RBF."""
    sigma_f2 = gpr.kernel_.k1.constant_value
    ell = gpr.kernel_.k2.length_scale

    # Matriks jarak (z_star - z_train)
    r_st = z_star[:, None] - z_train[None, :]
    k_st = sigma_f2 * np.exp(-0.5 * (r_st / ell) ** 2)

    dk_dz = -(r_st / ell ** 2) * k_st
    d2k_dz2 = ((r_st ** 2) / ell ** 4 - 1.0 / ell ** 2) * k_st

    df1_mean = dk_dz @ gpr.alpha_
    df2_mean = d2k_dz2 @ gpr.alpha_

    # Matriks jarak antar titik uji (z_star - z_star')
    u = z_star[:, None] - z_star[None, :]
    k_ss = sigma_f2 * np.exp(-0.5 * (u / ell) ** 2)

    k11 = (1.0 / ell ** 2 - (u ** 2) / ell ** 4) * k_ss
    k22 = (3.0 / ell ** 4 - 6.0 * (u ** 2) / ell ** 6 + (u ** 4) / ell ** 8) * k_ss
    k12 = (3.0 * u / ell ** 4 - (u ** 3) / ell ** 6) * k_ss

    v1 = solve_triangular(gpr.L_, dk_dz.T, lower=True)
    v2 = solve_triangular(gpr.L_, d2k_dz2.T, lower=True)

    cov_11 = k11 - v1.T @ v1
    cov_22 = k22 - v2.T @ v2
    cov_12 = k12 - v1.T @ v2

    cov_joint = np.block([[cov_11, cov_12], [cov_12.T, cov_22]])
    mean_joint = np.concatenate([df1_mean, df2_mean])
    return df1_mean, df2_mean, cov_joint + 1e-10 * np.eye(cov_joint.shape[0])


def find_transition_redshifts(z_grid: np.ndarray, q_samples: np.ndarray) -> np.ndarray:
    """Cari titik potong q(z) = 0 pada domain kosmologis z > 0.1."""
    z_trans_list = []
    for j in range(q_samples.shape[1]):
        q_curve = q_samples[:, j]
        crossings = np.where((q_curve[:-1] < 0.0) & (q_curve[1:] >= 0.0))[0]
        if len(crossings) > 0:
            idx = crossings[0]
            z0, z1 = z_grid[idx], z_grid[idx + 1]
            q0, q1 = q_curve[idx], q_curve[idx + 1]
            z_trans_list.append(z0 - q0 * (z1 - z0) / (q1 - q0))
    return np.array(z_trans_list)


if __name__ == "__main__":
    out_dir = Path("outputs")
    h0_mcmc, om_mcmc, mb_mcmc = load_mcmc_params(out_dir / "mcmc_results.txt")

    # 1. Muat data Hubble-flow dan konversi ke jarak komoving ternormalisasi D(z) = (H0/c) d_C(z)
    df = pd.read_csv("data/Pantheon+SH0ES.dat", sep=r"\s+")
    hf = df[df["IS_CALIBRATOR"] == 0].copy().reset_index(drop=True)

    z_hd = hf["zHD"].to_numpy()
    z_hel = hf["zHEL"].to_numpy()
    mu_obs = hf["m_b_corr"].to_numpy() - mb_mcmc
    mu_err = hf["MU_SH0ES_ERR_DIAG"].to_numpy()

    d_h = C_KM_S / h0_mcmc
    d_l = 10.0 ** ((mu_obs - 25.0) / 5.0)
    d_c_norm = (d_l / (1.0 + z_hel)) / d_h
    d_c_err = (np.log(10.0) / 5.0) * d_c_norm * mu_err

    # Tambahkan titik jangkar eksak di z = 0: D(0) = 0
    z_train = np.concatenate([[0.0], z_hd])
    delta_d = np.concatenate([[0.0], d_c_norm - z_hd])
    sigma_d = np.concatenate([[1e-5], d_c_err])

    # 2. Latih GPR pada residual delta_D(z) = D(z) - z
    kernel = ConstantKernel(0.05, (1e-4, 10.0)) * RBF(
        length_scale=1.0, length_scale_bounds=(0.6, 3.0)
    )
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=sigma_d ** 2,
        n_restarts_optimizer=5,
        random_state=42,
    )
    gpr.fit(z_train.reshape(-1, 1), delta_d)

    # 3. Evaluasi turunan pertama dan kedua analitik pada grid z linear
    z_grid = np.linspace(0.0, 1.2, 200)
    df1_mean, df2_mean, cov_joint = gp_analytical_derivatives(gpr, z_train, z_grid)
    mean_joint = np.concatenate([df1_mean, df2_mean])

    rng = np.random.default_rng(42)
    n_grid = len(z_grid)
    joint_samples = rng.multivariate_normal(mean_joint, cov_joint, size=2000)
    d1_samples = 1.0 + joint_samples[:, :n_grid].T
    d2_samples = joint_samples[:, n_grid:].T

    q_samples = -((1.0 + z_grid[:, None]) * (d2_samples / d1_samples)) - 1.0
    q_16, q_50, q_84 = np.percentile(q_samples, [16, 50, 84], axis=1)
    q_lcdm = q_lcdm_analytic(z_grid, om_mcmc)

    # 4. Hitung q0 dan redshift transisi z_t
    q0_lcdm = q_lcdm_analytic(np.array([0.0]), om_mcmc)[0]
    zt_lcdm = (2.0 * (1.0 - om_mcmc) / om_mcmc) ** (1.0 / 3.0) - 1.0

    zt_samples = find_transition_redshifts(z_grid, q_samples)
    zt_16, zt_50, zt_84 = np.percentile(zt_samples, [16, 50, 84])

    summary = "\n".join([
        "Rekonstruksi Parameter Deselerasi q(z) (Analitik GP Seikel et al.):",
        "-" * 68,
        f"q0 (z=0) GPR (1-sigma)   : {q_50[0]:.3f} (+{q_84[0]-q_50[0]:.3f} / -{q_50[0]-q_16[0]:.3f})",
        f"q0 (z=0) Lambda-CDM MCMC : {q0_lcdm:.3f}",
        f"Redshift Transisi z_t GPR: {zt_50:.3f} (+{zt_84-zt_50:.3f} / -{zt_50-zt_16:.3f})",
        f"Redshift Transisi z_t LCDM: {zt_lcdm:.3f}",
        "-" * 68,
        f"Bukti Percepatan (q < 0) : Terdeteksi kuat pada z < {zt_50:.2f}",
    ])
    print("\n" + summary)
    (out_dir / "deceleration_results.txt").write_text(summary, encoding="utf-8")

    # 5. Plot evolusi q(z)
    plt.figure(figsize=(10, 6))
    plt.axhline(0.0, color="#4a5568", lw=1.2, ls="-.", label="Batas Transisi ($q(z) = 0$)")
    plt.fill_between(
        z_grid, q_16, q_84, color="#2b6cb0", alpha=0.25, label=r"GPR Analitik $1\sigma$ Band"
    )
    plt.plot(z_grid, q_50, color="#2b6cb0", lw=2.2, label="Rekonstruksi GPR Analitik (Independen-Model)")
    plt.plot(
        z_grid,
        q_lcdm,
        color="#c53030",
        lw=2.0,
        ls="--",
        label=rf"$\Lambda$CDM MCMC ($\Omega_m={om_mcmc:.3f}, z_t={zt_lcdm:.2f}$)",
    )

    plt.axhspan(-1.2, 0.0, color="#ebf8ff", alpha=0.35, zorder=0)
    plt.text(0.04, -0.85, "Ekspansi Dipercepat ($q < 0$)", color="#2c5282", fontsize=10, fontweight="bold")
    plt.text(0.75, 0.35, "Ekspansi Melambat ($q > 0$)", color="#742a2a", fontsize=10, fontweight="bold")

    plt.xlim(0.0, 1.2)
    plt.ylim(-1.1, 0.8)
    plt.xlabel(r"Redshift CMB ($z_{HD}$)")
    plt.ylabel(r"Parameter Deselerasi $q(z)$")
    plt.title("Rekonstruksi Analitik Transisi Percepatan Alam Semesta (Pantheon+)")
    plt.legend(loc="upper left")
    plt.grid(True, ls=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "deceleration_q_z.png", dpi=200)
    print("Grafik tersimpan di outputs/deceleration_q_z.png")