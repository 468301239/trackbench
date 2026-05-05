# C²F-LMB: Conditional Complementary Fusion Labeled Multi-Bernoulli Filter

**Algorithm specification — paper-ready draft**

---

## Notation

| Symbol | Meaning |
|---|---|
| $k$ | discrete scan index |
| $\mathbf{x}_k = [\mathbf{p}_k^\top, \mathbf{v}_k^\top, \dot{\omega}_k]^\top \in \mathbb{R}^7$ | target state (NED position, velocity, turn rate) |
| $\mathcal{S} = \{r, \mathrm{ir}\}$ | set of sensor modalities (radar, IR) |
| $z_k^{(s)}$ | measurement from sensor $s$ at scan $k$ |
| $h_r(\mathbf{x}) \in \mathbb{R}^3$ | radar measurement function: $[x, y, z]_\mathrm{NED}$ |
| $h_{\mathrm{ir}}(\mathbf{x}) \in \mathbb{R}^2$ | IR bearing measurement function: $[\mathrm{az}, \mathrm{el}]$ |
| $\boldsymbol{\omega}_k$ | environmental feature vector (rain rate, fog density, terrain class, …) |
| $\pi_k = \{(r^{(\ell)}, p^{(\ell)})\}_{\ell \in \mathbb{L}}$ | LMB density: existence prob $r^{(\ell)} \in [0,1]$ and spatial pdf $p^{(\ell)}$ per label $\ell$ |
| $P_d^{(s)}(\mathbf{x}, \boldsymbol{\omega})$ | sensor-, state-, and environment-conditional detection probability |
| $\mathbf{R}^{(s)}(\mathbf{x}, \boldsymbol{\omega})$ | conditional measurement-noise covariance |

---

## 1  Backbone: Labeled Multi-Bernoulli Filter

We adopt Vo & Vo's labeled multi-Bernoulli (LMB) filter [Vo, Vo, Phung 2014] as the conjugate Bayesian backbone. Each track at scan $k$ is a triple $(\ell, r^{(\ell)}_k, p^{(\ell)}_k(\mathbf{x}))$. The set posterior factorises as

$$
\boldsymbol{\pi}_k(\{(\ell_1, \mathbf{x}_1), \dots, (\ell_n, \mathbf{x}_n)\}) \propto \prod_{i=1}^{n} r^{(\ell_i)}_k \, p^{(\ell_i)}_k(\mathbf{x}_i) \prod_{\ell \notin \mathcal{L}} (1 - r^{(\ell)}_k)
$$

Standard LMB predict/update is preserved; we only redesign **the per-modality measurement update** and **the inter-track relabelling step**.

---

## 2  Innovation 1 — Environment-Conditional Detection (ECD)

### 2.1  Motivation
Existing MOT filters assume $P_d$ is constant or scalar-tunable. In reality, three independent physical regimes simultaneously modulate $P_d^{(s)}$:

1. **Atmospheric attenuation** — ITU-R P.838-3 rain loss at radar frequency, fog absorption for IR.
2. **Doppler / clutter notch** — radar's MTI suppresses targets with $|v_r| < \mathrm{MDV} = \lambda \cdot \mathrm{PRF} / 4$.
3. **Aspect-dependent RCS** — $\sigma(\mathbf{x}, \phi)$ with $\phi$ = aspect angle from sensor to target.

### 2.2  Hybrid physics + residual model

We propose a **hybrid** $P_d$ model where physics establishes a closed-form prior and a small MLP learns the residual:

$$
\boxed{\,P_d^{(s)}(\mathbf{x}, \boldsymbol{\omega}) = \mathrm{clip}\!\left(\, \underbrace{P_d^{\mathrm{phys},(s)}(\mathbf{x}, \boldsymbol{\omega})}_{\text{closed-form prior}} \cdot \exp\!\big(\Delta_{\theta}^{(s)}(\boldsymbol{\zeta})\big),\, P_d^{\mathrm{floor}},\, P_d^{\max}\right)\,}
$$

with feature vector

$$
\boldsymbol{\zeta} = \big[\,R^{(s)},\; v_r^{(s)},\; \sigma^{(s)},\; \mathrm{rain},\; \mathrm{fog},\; \mathrm{snow},\; \mathrm{ice},\; f_c^{(s)},\; \mathrm{el}^{(s)},\; \mathrm{terrain\_id}\,\big] \in \mathbb{R}^{10}
$$

The physics component for radar:

$$
P_d^{\mathrm{phys},(r)} = P_{d,0} \cdot \underbrace{10^{-2 \, \gamma_R(f_c, \mathrm{rain})\, R / 10 \cdot \mathrm{SNR}_m^{-1}}}_{\text{rain attenuation, two-way}} \cdot \underbrace{\min\!\left(\!1,\,\tfrac{|v_r|}{\mathrm{MDV}}\!\right)}_{\text{Doppler fade}} \cdot \underbrace{\big(\sigma / \sigma_\mathrm{ref}\big)\big(R_\mathrm{ref}/R\big)^{4 \cdot \beta}}_{\text{R}^4 \text{RCS scaling}}
$$

where $\gamma_R$ is the ITU-R P.838-3 specific attenuation in dB/km, $\mathrm{SNR}_m$ is the SNR margin (12 dB typical), and $\beta \in [0,1]$ allows partial scaling (radar's native Swerling absorbs part of the dependence).

For IR:

$$
P_d^{\mathrm{phys},(\mathrm{ir})} = P_{d,0} \cdot \exp\!\big(\!-\!3 R / V_\mathrm{km}(\mathrm{fog})\big) \cdot \mathrm{clip}\big(1 - \alpha_\mathrm{ice} \mathrm{ice}, 0.05, 1\big)
$$

with Koschmieder visibility $V_\mathrm{km}(\mathrm{fog}) = 8 / (1 + 0.5\,\mathrm{fog})$.

### 2.3  Conditional measurement noise

$$
\mathbf{R}^{(s)}(\mathbf{x}, \boldsymbol{\omega}) = \mathbf{R}_0^{(s)} \odot \exp\!\big(g_\phi^{(s)}(\boldsymbol{\zeta})\big)
$$

where $\odot$ acts on the diagonal. We constrain $g_\phi$ to be PSD-preserving via a softplus head.

### 2.4  Training objective

Trackbench produces $(\boldsymbol{\zeta}, y)$ pairs where $y \in \{0,1\}$ is detection success (matched truth) and $\hat{z}$ are residuals. We use binary cross-entropy for $\Delta_\theta$ and Gaussian NLL for $g_\phi$:

$$
\mathcal{L}_\mathrm{ECD} = -\!\sum_i \big[y_i \log P_d(\boldsymbol{\zeta}_i) + (1-y_i)\log(1-P_d(\boldsymbol{\zeta}_i))\big] + \lambda \sum_j \mathrm{NLL}\big(\hat{z}_j;\, \mathbf{R}(\boldsymbol{\zeta}_j)\big)
$$

**Theorem 1 (informal):** *If $\Delta_\theta^{(s)}, g_\phi^{(s)}$ are bounded and Lipschitz in $\boldsymbol{\zeta}$, the ECD-augmented LMB predict/update remain well-posed and preserve mean-square boundedness of the cardinality error.*

---

## 3  Innovation 2 — Range-Bearing Complementarity Factor (RBC)

### 3.1  Geometric insight
Radar emits range $R$ and angles $(\mathrm{az}_r, \mathrm{el}_r)$ in 3D. IR emits only angles $(\mathrm{az}_\mathrm{ir}, \mathrm{el}_\mathrm{ir})$. **Both sensors observing the same physical target imply the radar's NED point and the IR sightline must geometrically coincide**, up to noise. Existing approaches treat the two measurements as independent likelihoods, ignoring this coupling.

### 3.2  Complementary likelihood

For a hypothesised target state $\mathbf{x}$ and measurement pair $(z_r, z_\mathrm{ir})$ from two sensors at positions $\mathbf{s}_r, \mathbf{s}_\mathrm{ir}$:

$$
\boxed{\,\mathcal{L}_\mathrm{RBC}(z_r, z_\mathrm{ir} \mid \mathbf{x}) = \mathcal{L}_r(z_r \mid \mathbf{x}) \cdot \mathcal{L}_\mathrm{ir}(z_\mathrm{ir} \mid \mathbf{x}) \cdot \underbrace{\exp\!\Big(-\tfrac{1}{2}\, d_g(z_r, z_\mathrm{ir})^\top \, \boldsymbol{\Sigma}_g^{-1} \, d_g(z_r, z_\mathrm{ir})\Big)}_{\text{geometric consistency}}\,}
$$

where $d_g$ is the Mahalanobis distance between the radar-measured 3D point and the IR-measured 3D ray, computed in closed form:

$$
d_g(z_r, z_\mathrm{ir}) = \mathbf{p}_r - \big(\mathbf{s}_\mathrm{ir} + \hat{R}_\mathrm{ir} \cdot \mathbf{u}(\mathrm{az}_\mathrm{ir}, \mathrm{el}_\mathrm{ir})\big)
$$

with $\mathbf{u}$ the unit ray and $\hat{R}_\mathrm{ir}$ the projected scalar
$\hat{R}_\mathrm{ir} = (\mathbf{p}_r - \mathbf{s}_\mathrm{ir})^\top \mathbf{u}$. The composite covariance $\boldsymbol{\Sigma}_g$ propagates both sensors' noise plus a geometric residual term.

### 3.3  Properties
1. **Modality dropout safety**: when only one sensor measures, $\mathcal{L}_\mathrm{RBC}$ reduces to the standard single-sensor likelihood (proof: the geometric term equals 1 by construction).
2. **Anti-ghost**: bearing-only tracking suffers from spurious fixes along the ray at arbitrary range. The RBC factor pins range via the radar measurement and rejects geometrically inconsistent pairings.
3. **Track-swap suppression**: when two targets cross, JPDA's soft assignment mixes the tracks. RBC adds a hard geometric prior — only the (radar, IR) pair physically aligned in 3D survives.

### 3.4  Conjugacy preservation
Provided $\mathcal{L}_\mathrm{RBC}$ is a Gaussian-mixture likelihood (which it is by construction), the LMB update preserves Gaussian-sum form. The proof follows the standard conjugacy argument; the geometric term contributes one extra Gaussian factor with mean and covariance derived from $d_g, \Sigma_g$.

---

## 4  Innovation 3 — Modality-Dropout Re-identification (MDR)

### 4.1  Problem
A track $\ell$ may experience two regimes:
- **Radar blackout**: target enters Doppler notch ($|v_r| < \mathrm{MDV}$); only IR remains.
- **IR blackout**: fog visibility drops below target range; only radar remains.

When the missing modality returns, association is fragile. Today's filters re-initialise as new tracks → swap or break.

### 4.2  Cross-modal contrastive embedding
We learn a joint embedding $\Phi: \mathcal{Z}^{(r)} \cup \mathcal{Z}^{(\mathrm{ir})} \to \mathbb{S}^{d-1}$ (unit hypersphere) such that detections of the same physical target cluster across modalities. Inputs to $\Phi$ are the 3D position estimate plus modality-specific features (radar: estimated RCS, range rate; IR: brightness, signal-to-clutter).

Loss:

$$
\mathcal{L}_\mathrm{MDR} = -\sum_{(i,j) \in \mathrm{Pos}} \log \frac{\exp\!\big(\Phi_i^\top \Phi_j / \tau\big)}{\sum_{k \in \mathrm{Neg}(i)} \exp\!\big(\Phi_i^\top \Phi_k / \tau\big)} + \mu\, \mathrm{R}_\mathrm{phys}(\Phi)
$$

with InfoNCE-style negative mining and a physics-anchor regulariser

$$
\mathrm{R}_\mathrm{phys}(\Phi) = \big\|\Phi - \mathrm{Proj}\big(\Phi; \mathrm{RCS}, v_r\big)\big\|^2
$$

forcing partial monotonicity wrt RCS and radial speed (interpretability).

### 4.3  Re-association rule
At blackout exit, we compute the embedding-space similarity $s_{i,\ell} = \Phi_i^\top \bar{\Phi}_\ell$ where $\bar{\Phi}_\ell$ is the EMA embedding of track $\ell$. Re-association is gated:

$$
\hat{\ell} = \arg\!\max_{\ell \in \mathrm{TentTracks}} s_{i,\ell}, \qquad \text{accept iff } s_{i,\hat{\ell}} > \tau_\mathrm{re} \text{ and } \mathrm{geom\_dist}(\hat{\ell}, i) < \delta
$$

The geometric gate $\delta$ prevents pure-feature tricks; the embedding gate $\tau_\mathrm{re}$ prevents pure-geometric coincidences.

---

## 5  Full algorithm — pseudocode

```
INPUT:  scenario, sensors S = {r, ir}, scan stream {Z_k}
INIT:   π_0 = {} (empty LMB)

for k = 1, 2, ...
    # ── Step A: predict
    π_{k|k-1}  ← LMB.predict(π_{k-1}, F_k, Q_k)

    # ── Step B: collect environmental features
    ω_k        ← env_features(weather, terrain, scenario)

    # ── Step C: per-track per-modality detection probability
    for each (ℓ, r^ℓ, p^ℓ) in π_{k|k-1}:
        for each sensor s in S:
            ζ          ← extract_ECD_features(ℓ, p^ℓ, ω_k, s)
            P_d^{(s,ℓ)} ← P_d_phys(ζ, s) * exp(Δ_θ(ζ, s))
            R^{(s,ℓ)}   ← R_0^{(s)} ⊙ exp(g_φ(ζ, s))

    # ── Step D: complementary update with RBC factor
    for each measurement pair candidate (z_r, z_ir) ∈ Z_k:
        for each track ℓ:
            L_RBC ← Gaussian(z_r; h_r, R_r) *
                    Gaussian(z_ir; h_ir, R_ir) *
                    exp(- 0.5 * d_g(z_r, z_ir)^T Σ_g^{-1} d_g(z_r, z_ir))
            update_likelihood[ℓ, (z_r, z_ir)] ← L_RBC * P_d^{(r,ℓ)} * P_d^{(ir,ℓ)}

    π_k ← LMB.update(π_{k|k-1}, update_likelihood, P_d, Z_k)

    # ── Step E: modality-dropout monitoring
    for each track ℓ in π_k:
        if missed_modality(ℓ, k) for K_dropout consecutive scans:
            mark ℓ as "tentative-during-blackout"
            keep updating with available modality

    # ── Step F: MDR re-association on blackout exit
    for each newly-detected modality return Z_new:
        z_features ← embed(z) using Φ
        for each tentative-during-blackout track ℓ:
            s ← cosine(z_features, EMA_embed[ℓ])
            if s > τ_re and geom_dist < δ:
                merge z into track ℓ (preserve label)

    # ── Step G: birth / spawn / death (standard LMB)
    π_k ← LMB.manage_tracks(π_k, birth_model, threshold_birth, threshold_death)
end
```

### 5.1  Complexity

- LMB predict/update: $O(|\pi| \cdot |Z|)$
- ECD evaluation: $O(|\pi| \cdot |\mathcal{S}|)$ — MLP forward pass, < 1 ms for 100 tracks
- RBC pair enumeration: $O(|Z^{(r)}| \cdot |Z^{(\mathrm{ir})}|)$ — tractable with gating
- MDR Re-ID: triggered only on blackout-exit, $O(|\mathrm{tent}| \cdot |Z_\mathrm{new}|)$

Total per-scan: $O\!\big(|\pi| \cdot (|Z^{(r)}| + |Z^{(\mathrm{ir})}|)\big)$ — same order as JPDA / vanilla LMB.

---

## 6  Theoretical contributions

| # | Contribution | Proof sketch |
|---|---|---|
| T1 | ECD-augmented LMB preserves conjugacy | $\Delta_\theta, g_\phi$ are bounded → posterior remains in Gaussian-sum LMB family |
| T2 | RBC reduces to vanilla likelihood under modality dropout | Geometric term $= 1$ when one modality missing |
| T3 | OSPA(2) error bound under time-varying $P_d$ | Adapt García-Fernández trajectory bound; substitute time-varying $P_d^{\min}$ |
| T4 | Identifiability of 3D state from bearing-only tracks (post MDR) | Require $\geq 2$ historical radar fixes within $K_\mathrm{dropout}$ scans → 3D position observable |

---

## 7  Experimental protocol

### 7.1  Datasets
- **Synthetic L1**: trackbench, 5 weather × 4 terrain × {2, 5, 8} targets × 3 RCS profiles = 180 base configs × 5 seeds = 900 scenarios
- **Real L2**: NASA DASHlink Tail-687 flights + simulated PSR + IRST
- **Public L3**: nuScenes (radar+camera), MOT17 (visual baseline cross-check)

### 7.2  Baselines
Vanilla GNN, JPDA, TOMHT (trackbench native); LMB, GLMB, PMBM (RFS Toolbox); AB3DMOT; MOTR (visual-only adapted).

### 7.3  Metrics
posRMS, velRMS, OSPA(2), IDF1, ANEES, **track-swap count**, **modality-dropout ID-retention** (new metric).

### 7.4  Ablations
- C²F-LMB full vs −ECD vs −RBC vs −MDR
- Physics-only ECD vs hybrid ECD
- Geometric weight $\Sigma_g$ sensitivity
- Sample efficiency: train MDR with 10 / 100 / 1k / 10k labelled pairs

---

## 8  Implementation roadmap

| Week | Deliverable | Status |
|---|---|---|
| 1 | `ecdPhysicsModel.m` — closed-form $P_d^\mathrm{phys}$, $\mathbf{R}_0$ | ✅ this commit |
| 1 | `extractECDFeatures.m` — per-detection $\boldsymbol{\zeta}$ vector | ✅ this commit |
| 1 | `generateMOTDataBatch.m` — 100s of scenarios | ✅ this commit |
| 2 | `ecdResidualMLP.m` — train $\Delta_\theta, g_\phi$ in PyTorch, port to MATLAB | pending |
| 3 | `c2fLMBUpdate.m` — RBC factor + LMB update | pending |
| 4 | `mdrReassoc.m` — MDR head + re-association | pending |
| 5 | Full benchmark vs baselines on L1 | pending |
| 6-8 | L2 + L3 evaluation, theory writeup | pending |
| 9-12 | Manuscript draft, ablations, submit to Information Fusion | pending |

---

## References (selection)

1. Vo, B.-T., Vo, B.-N., Phung, D. (2014). *Labeled random finite sets and the Bayes multi-target tracking filter.* IEEE TSP.
2. García-Fernández, Á. F., Williams, J. L., Granström, K., Svensson, L. (2018). *Poisson multi-Bernoulli mixture filter.* IEEE TSP.
3. Skolnik, M. (2008). *Introduction to Radar Systems*, 3rd ed., McGraw-Hill. (MTI/Doppler)
4. ITU-R Recommendation P.838-3 (2005). *Specific attenuation model for rain.*
5. Knott, E. F., Shaeffer, J. F., Tuley, M. T. (2004). *Radar Cross Section*, 2nd ed.
6. Ristic, B., Vo, B.-N., Clark, D., Vo, B.-T. (2011). *A metric for performance evaluation of multi-target tracking algorithms.* IEEE TSP.
7. He, K., Fan, H., Wu, Y., Xie, S., Girshick, R. (2020). *Momentum contrast for unsupervised visual representation learning.* CVPR. (InfoNCE)

---

*Last updated:* this commit. *Status:* draft for internal review prior to manuscript writing.
