from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import quad

C_KM_S = 299792.458  # Kecepatan cahaya (km/s)

# 1. Muat katalog observasi Pantheon+SH0ES
df = pd.read_csv("data/Pantheon+SH0ES.dat", sep=r"\s+")
print(f"Total baris observasi : {len(df)}")
print(f"Supernova unik (CID)  : {df['CID'].nunique()}")
print(f"Rentang redshift zHD  : {df['zHD'].min():.5f} - {df['zHD'].max():.5f}")

# 2. Model kosmologi Friedmann Lambda-CDM datar
def e_inv(z: float, omega_m: float) -> float:
    return 1.0 / np.sqrt(omega_m * (1.0 + z) ** 3 + (1.0 - omega_m))

def distance_modulus_lcdm(z_hd: np.ndarray, z_hel: np.ndarray, h0: float, omega_m: float) -> np.ndarray:
    d_c = np.array([quad(e_inv, 0.0, z, args=(omega_m,))[0] for z in z_hd]) * (C_KM_S / h0)
    # Faktor (1 + z_hel) mengoreksi dilatasi waktu dan pergeseran energi foton
    d_l = (1.0 + z_hel) * d_c
    return 5.0 * np.log10(d_l) + 25.0

z_grid = np.logspace(np.log10(df["zHD"].min()), np.log10(df["zHD"].max()), 300)
mu_planck = distance_modulus_lcdm(z_grid, z_grid, h0=67.4, omega_m=0.315)
mu_shoes = distance_modulus_lcdm(z_grid, z_grid, h0=73.04, omega_m=0.334)

# 3. Plot Diagram Hubble
out_dir = Path("outputs")
out_dir.mkdir(exist_ok=True)

plt.figure(figsize=(10, 6))
plt.errorbar(
    df["zHD"],
    df["MU_SH0ES"],
    yerr=df["MU_SH0ES_ERR_DIAG"],
    fmt=".",
    color="#4a5568",
    ecolor="#cbd5e0",
    alpha=0.5,
    markersize=4,
    label="Pantheon+SH0ES (N=1701)",
)
plt.plot(z_grid, mu_planck, color="#2b6cb0", lw=2, label=r"$\Lambda$CDM Planck 2018 ($H_0=67.4, \Omega_m=0.315$)")
plt.plot(z_grid, mu_shoes, color="#c53030", lw=2, ls="--", label=r"$\Lambda$CDM SH0ES ($H_0=73.04, \Omega_m=0.334$)")

plt.xscale("log")
plt.xlabel("Redshift CMB ($z_{HD}$)")
plt.ylabel("Modulus Jarak $\\mu$ (mag)")
plt.title("Diagram Hubble Supernova Tipe Ia (Pantheon+)")
plt.legend()
plt.grid(True, which="both", ls=":", alpha=0.5)
plt.tight_layout()
plt.savefig(out_dir / "hubble_diagram.png", dpi=200)
print("Grafik tersimpan di outputs/hubble_diagram.png")