# Model-Independent Reconstruction of Cosmic Expansion from Pantheon+ Supernovae

Analisis kosmologi observasional menggunakan katalog empiris **Pantheon+SH0ES** ($N = 1701$ Supernova Tipe Ia; Brout et al., 2022) untuk mengestimasi parameter kosmologi $\Lambda$CDM datar dan merekonstruksi sejarah ekspansi alam semesta secara independen-model.

## Struktur Proyek

```text
pantheon-cosmology/
├── data/
│   ├── Pantheon+SH0ES.dat
│   └── Pantheon+SH0ES_STAT+SYS.cov
├── scripts/
│   ├── 00_download_data.py          # Unduh katalog dan matriks kovariansi resmi
│   ├── 01_hubble_diagram.py         # Plot diagram Hubble observasi vs Planck & SH0ES
│   ├── 02_mcmc_lcdm.py              # Inferensi Bayesian MCMC (emcee) dengan kovariansi penuh
│   ├── 03_ml_reconstruction.py      # Komparasi Lambda-CDM, Gaussian Process, dan XGBoost
│   └── 04_deceleration_parameter.py # Rekonstruksi analitik GP untuk q(z) dan redshift transisi
├── outputs/
│   ├── hubble_diagram.png
│   ├── mcmc_corner.png
│   ├── mcmc_results.txt
│   ├── ml_comparison.png
│   ├── model_metrics.txt
│   ├── deceleration_q_z.png
│   └── deceleration_results.txt
├── requirements.txt
└── README.md
```

## Ringkasan Hasil Utama

1. **Inferensi Bayesian MCMC ($\Lambda$CDM Datar, $N = 1701$)**
   - $H_0 = 73.453^{+1.040}_{-1.035}\ \text{km s}^{-1}\ \text{Mpc}^{-1}$
   - $\Omega_m = 0.334^{+0.019}_{-0.018}$
   - $M_B = -19.247 \pm 0.030\ \text{mag}$
   - $\chi^2 / \text{dof} = 1522.42 / 1698 = 0.8966$

2. **Komparasi Rekonstruksi Ekspansi (5-Fold CV, $N = 1624$ Hubble-Flow)**
   - **Bayesian $\Lambda$CDM:** $\text{RMSE} = 0.1630\ \text{mag}$, $\text{MAE} = 0.1182\ \text{mag}$, $\chi^2_{\text{diag}} = 711.17$
   - **Gaussian Process (GPR):** $\text{RMSE} = 0.1632\ \text{mag}$, $\text{MAE} = 0.1185\ \text{mag}$, $\chi^2_{\text{diag}} = 712.46$
   - **XGBoost Regressor:** $\text{RMSE} = 0.1857\ \text{mag}$, $\text{MAE} = 0.1299\ \text{mag}$, $\chi^2_{\text{diag}} = 840.78$

3. **Parameter Deselerasi $q(z)$ dan Transisi Percepatan (Analitik GP)**
   - $q_0$ (GPR): $-0.488^{+0.037}_{-0.036}$ vs $\Lambda$CDM MCMC: $-0.499$
   - Redshift transisi $z_t$ (GPR): $0.499^{+0.080}_{-0.060}$ vs $\Lambda$CDM MCMC: $0.586$

## Cara Menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/00_download_data.py
python scripts/01_hubble_diagram.py
python scripts/02_mcmc_lcdm.py
python scripts/03_ml_reconstruction.py
python scripts/04_deceleration_parameter.py
```

## Referensi

- Brout, D., et al. (2022). *The Pantheon+ Analysis: Cosmological Constraints*. The Astrophysical Journal, 938(2), 110.
- Seikel, M., Clarkson, C., & Smith, M. (2012). *Reconstruction of dark energy and expansion dynamics using Gaussian processes*. JCAP, 06, 036.