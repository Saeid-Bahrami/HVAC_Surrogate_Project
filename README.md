<div align="center">
  <a href="https://saeidbahrami.com/AI-CFDLab">
    <img src="https://raw.githubusercontent.com/Saeid-Bahrami/Saeid-Bahrami/main/banner.jpg" alt="Saeid Bahrami - SciML & Thermo-Fluid Physics Banner" width="100%" style="border-radius: 8px;" />
  </a>

  <br />
  <br />

  <a href="https://saeidbahrami.com/AI-CFDLab">
    <img src="https://img.shields.io/badge/Live_Demo-AI--CFDLab-0055ff?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Live Browser Inference" />
  </a>
  <a href="https://saeidbahrami.com/cfd-lab">
    <img src="https://img.shields.io/badge/Classical_Solver-CFD_Lab-1f2937?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Classical CFD Lab" />
  </a>
  <a href="https://github.com/Saeid-Bahrami/SciML-Thermo-Fluid">
    <img src="https://img.shields.io/badge/Core_Engine-SciML--Thermo--Fluid-009688?style=for-the-badge&logo=github&logoColor=white" alt="Core Physics Engine" />
  </a>
</div>

---

## Fourier Neural Operator (FNO) Fluid-Thermal Surrogate (Live Inference)

This deployment repository serves a lightweight **2D Fourier Neural Operator (FNO)** microservice for rapid surrogate prediction of coupled fluid-thermal fields. Given parametric inlet velocity ($V_{\text{in}} \in [0.5, 3.0]\,\text{m/s}$) and inlet temperature ($T_{\text{in}} \in [288.15, 303.15]\,\text{K}$) boundary conditions on a $64 \times 64$ grid, the service predicts steady-state velocity ($V_x$, $V_y$) and temperature ($T$) fields directly on standard CPU instances.

The underlying 2D laminar Boussinesq Navier–Stokes/energy solver, Latin Hypercube Sampling (LHS) dataset generator, and PyTorch training pipeline reside in the core repository: **[SciML-Thermo-Fluid](https://github.com/Saeid-Bahrami/SciML-Thermo-Fluid)**.

* **Launch Live Browser Inference (FNO Surrogate):** [saeidbahrami.com/AI-CFDLab](https://saeidbahrami.com/AI-CFDLab)
* **Compare with the Classical Numerical Solver:** [saeidbahrami.com/cfd-lab](https://saeidbahrami.com/cfd-lab)

---

### Deployment Architecture

* **Warm-Instance RAM Caching:** Pre-trained operator weights (`weights_real_v2.npz`) are loaded into RAM during FastAPI `lifespan` startup for sub-second inference on active instances, paired with client-side idle pre-warming to mitigate on-demand instance wake-up latency.
* **Pickle-Free Weight Loading:** Model parameters are deserialized directly from a compressed NumPy archive (`allow_pickle=False`) and evaluated under `@torch.inference_mode()` on CPU.
* **Containerized Reproducibility:** Packaged with a minimal CPU-only Docker image for portable cloud or local evaluation.

```text
HVAC_Surrogate_Project/             # Cloud Inference Microservice
├── app.py                          # FastAPI REST endpoint for real-time FNO inference
├── Dockerfile                      # CPU-optimized container specification
├── requirements.txt                # Pinned runtime dependencies
├── weights_real_v2.npz             # Compressed NumPy weight archive (pickle-free)
└── README.md                       # Deployment setup & live web interface link
```

---

### Local Verification via Docker

```bash
docker build -t fno-fluid-thermal-surrogate .
docker run -p 10000:10000 fno-fluid-thermal-surrogate
```

Once running, send parametric boundary-condition payloads to the FastAPI `POST /predict` endpoint, check service readiness at `GET /`, or inspect the interactive OpenAPI schema at `http://localhost:10000/docs`.

---

<div align="center">
  <p>
    <a href="https://github.com/Saeid-Bahrami/SciML-Thermo-Fluid"><b>Core Physics & Training Repository</b></a>  • 
    <a href="https://saeidbahrami.com"><b>Portfolio & Web Lab</b></a>  • 
    <a href="mailto:mail@saeidbahrami.com"><b>Contact</b></a>
  </p>
</div>
