<h1 align="center">
  <b>Moving From Static, Unverified Skill Matching Toward a Dynamic and Explainable Framework for Part-Time Workforce Platforms</b>
</h1>
 
## Table of Contents
 
1. [Overview](#1-overview)
2. [Key Features](#2-key-features)
3. [Repository Structure](#3-repository-structure)
4. [Requirements](#4-requirements)
5. [System Architecture](#5-system-architecture)
6. [Environment and Installation](#6-environment-and-installation)
7. [Experimental Setup](#7-experimental-setup)
8. [Results](#8-results)
9. [Output](#9-output)
10. [Results and Impact](#10-results-and-impact)
11. [Limitations](#11-limitations)
12. [Research Paper](#12-research-paper)
13. [Articles Published / References](#13-articles-published--references)
14. [Authors](#14-authors)
 
---
 
## 1. Overview
 
Existing worker–task matching systems typically depend on self-reported resumes and static profiles. They rarely verify whether a claimed skill is genuine, and they do not learn from how workers actually perform.
 
**SkillMatch** is a working prototype of a *dynamic, verified, and explainable* matching framework for part-time workforce platforms. It:
 
- separates **claimed**, **verified**, and **demonstrated** skills;
- scores every worker–task pair with a weighted compatibility function, preceded by a feasibility gate;
- updates worker proficiency from completed-task outcomes;
- produces a factor-level explanation for every recommendation;
- performs stable two-sided assignment; and
- exposes the results through a Flask web dashboard.
 
Because real data containing verified proficiency and task outcomes are not publicly available, the framework is evaluated in a **controlled, time-aware simulation** with known ground truth (600 workers, 600 evaluation tasks per run, six epochs, 20 random seeds).
 
### Compatibility Score
 
```
M(w, t) = α·S_skill + β·S_ver + γ·S_exp + δ·S_pref + ε·S_avail + ζ·S_perf
```
 
| Term | Meaning |
|---|---|
| `S_skill` | Semantic skill similarity |
| `S_ver` | Verified capability |
| `S_exp` | Experience relevance |
| `S_pref` | Bilateral preference alignment |
| `S_avail` | Temporal and location availability |
| `S_perf` | Demonstrated performance from completed tasks |
 
The coefficients are non-negative, sum to one, and are tuned by random search on separate development seeds.
 
### Profile Update Rule
 
```
p_new(s) = (1 − λ_eff) · p_old(s) + λ_eff · E(s)        λ = 0.3, feedback reliability = 0.8  →  λ_eff = 0.24
```
 
---
 
## 2. Key Features
 
| Feature | Description |
|---|---|
| Skill taxonomy | 48 skills in 8 clusters with a skill-similarity graph |
| Evidence status | Each worker–skill pair is `none`, `claimed`, `verified`, `demonstrated`, or `rejected` |
| Feasibility gate | Hard constraints on availability, location, and mandatory verified evidence are applied before ranking |
| Dynamic profiles | Proficiency is updated from noisy task outcomes, applied only when evidence meets the verification policy |
| Explainability | Each factor contribution `wᵢ·Sᵢ` is listed, blocking factors are flagged, and verified skills are distinguished from merely claimed ones |
| Stable assignment | Task-proposing deferred acceptance over task-side scores and worker-side preferences |
| Dashboard | Flask interface showing the top-5 workers per task with explanations, and a feedback form that updates profiles immediately |
 
---
 
## 3. Repository Structure
 
```
skillmatch/
├── app.py                    # Flask dashboard (presentation layer)
├── run_experiments.py        # Weight tuning, main test run, ablations, sweeps, fairness, latency
├── make_figures.py           # Generates results/fig_*.png
├── make_report.py            # Generates results/PAPER_RESULTS.md (all tables)
├── requirements.txt
├── PAPER_TEXT.md
├── skillmatch/
│   ├── taxonomy.py           # Skills, clusters, similarity graph
│   ├── simulate.py           # Synthetic workers/tasks, claim inflation, hidden ground truth
│   ├── model.py              # M(w,t), feasibility gate, profile update, explanations, matching
│   ├── pipeline.py           # Time-aware epochs, baselines, ranking metrics
│   └── embed.py              # Optional SBERT hook (replaces the skill-graph similarity)
├── results/                  # CSVs, JSON, figures, PAPER_RESULTS.md
└── docs/
    ├── paper/                # Research paper (PDF)
    ├── screenshots/          # Output screenshots used in this README
    └── skillmatch_architecture.png
```
 
---
 
## 4. Requirements
 
* **Operating System:** A 64-bit OS (tested on Microsoft Windows).
* **Development Environment:** Python 3.10 or later in a virtual environment (tested on Python 3.10.11).
* **Scientific Computing:** NumPy, pandas, and SciPy for the simulator, scoring, and statistics.
* **Machine Learning:** scikit-learn for the baseline models and evaluation utilities.
* **Visualisation:** Matplotlib for the result figures.
* **Web Framework:** Flask for the dashboard (presentation layer).
* **Hardware:** Single-process CPU execution; no GPU is required.
* **Optional:** A pretrained sentence encoder (SBERT) can replace the skill-graph similarity through `skillmatch/embed.py`.
* **Version Control:** Git and GitHub for code management.
* **IDE:** Visual Studio Code for coding, debugging, and version control integration.
* **Install all dependencies:** `pip install -r requirements.txt`
 
---
 
## 5. System Architecture
 
<img width="1022" height="1299" alt="skillmatch_architecture" src="https://github.com/user-attachments/assets/257b317e-640a-47d4-96b1-df27d2252373" />

<p align="center"><i>Figure A. SkillMatch system architecture.</i></p>
 
```mermaid
flowchart TD
    A[taxonomy.py<br/>48 skills, 8 clusters, similarity graph] --> B[simulate.py<br/>workers, tasks, claim inflation, hidden ground truth]
    B --> C[Evidence status per worker-skill<br/>none / claimed / verified / demonstrated / rejected]
    C --> D[model.py: Feasibility gate<br/>availability, location, mandatory verified evidence]
    D --> E[model.py: Compatibility score M of w,t<br/>S_skill, S_ver, S_exp, S_pref, S_avail, S_perf]
    E --> F[Ranking and factor-level explanation<br/>top-5 workers per task]
    F --> G[Stable assignment<br/>task-proposing deferred acceptance]
    G --> H[app.py: Flask dashboard<br/>top-5 with explanations and feedback form]
    H --> I[Profile update<br/>lambda_eff = 0.24]
    I -.updated proficiency.-> C
    J[pipeline.py and run_experiments.py<br/>epochs, baselines, metrics] -.evaluates.-> E
```
 
| Layer | Module |
|---|---|
| Skill knowledge | `skillmatch/taxonomy.py` |
| Data and ground truth | `skillmatch/simulate.py` |
| Scoring, gate, update, explanations, matching | `skillmatch/model.py` |
| Evaluation (epochs, baselines, metrics) | `skillmatch/pipeline.py`, `run_experiments.py` |
| Presentation | `app.py` (Flask) |
 
---
 
## 6. Environment and Installation
 
### Tested Environment
 
| Component | Version |
|---|---|
| Operating system | Microsoft Windows |
| Python | 3.10.11 (virtual environment) |
| NumPy | 2.2.6 |
| pandas | 2.3.3 |
| SciPy | 1.15.3 |
| scikit-learn | 1.7.2 |
| Matplotlib | 3.10.9 |
| Flask | 3.1.3 |
| Execution | Single-process CPU |
| IDE | Visual Studio Code |
 
<p align="center">
  <img src="docs/screenshots/01_environment.png" alt="Python version and installed packages" width="45%">
</p>
<p align="center"><i>Figure 1. Python runtime and installed package versions.</i></p>
 
---
 
### Experiment Run
 
The complete suite finishes in **442 seconds** on a single CPU process. The console output below shows weight tuning on development seeds, the main test run, and the sensitivity sweeps.
 
<p align="center">
  <img src="docs/screenshots/02_experiment_run.png" alt="Console output of run_experiments.py" width="55%">
</p>
<p align="center"><i>Figure 2. Console output of <code>run_experiments.py</code>.</i></p>
 
---
 
## 7. Experimental Setup
 
| Parameter | Value |
|---|---|
| Workers | 600 |
| New tasks ranked per epoch | 100 (600 evaluation tasks per run) |
| Epochs | 6 (epoch 0 is the cold start) |
| Historical hires fed back per epoch | 300 (claim-based matching, i.e. a static platform) |
| Workers who inflate claims | 35% (2–4 skills they do not hold) |
| Verification access | Group A: 0.80, Group B: 0.50 |
| Verifier accuracy | Accepts a true skill with probability 0.92 and a false claim with probability 0.08 |
| Outcome noise (SD) | 0.12 |
| Weight tuning | Random search, 600 candidate vectors per variant |
| Development seeds | 100–104 |
| Test seeds | 0–19 |
| Sweep seeds | 200–209 |
 
**Baselines**
 
1. TF-IDF keyword matching
2. Semantic matching (skill graph, standing in for embedding-based matching)
3. Gradient-boosted supervised ranker, trained on earlier epochs only
4. Two-sided preference matching
5. Weight-tuned claims-only control (same tuning budget, no verification or performance terms)
 
**Metrics:** P@1, P@5, R@5, F1@5, and NDCG@5 with 95% confidence intervals over seeds, plus paired t-tests for the ablations.
 
---
 
## 8. Results
 
All values are mean ± 95% CI over simulation seeds. The oracle uses ground truth and is a ceiling, not a real system.
 
### 8.1 Headline Findings
 
| Finding | Result |
|---|---|
| Full framework NDCG@5 | **0.903** (baselines: 0.261–0.792) |
| Tuned claims-only control | 0.847, so the full framework improves on it by +0.056 |
| Contribution of verification | +0.020 NDCG@5 (20/20 seeds, p < 0.001) |
| Contribution of profile updates | +0.006 average, about +0.013 by epoch 5 |
| Assignment success (deferred acceptance) | 85.4% for the full framework, against 67.0% (two-sided preference) and 60.0% (supervised ranker) |
| Fairness cost | Group B is under-represented in the top-5 by 3.9 percentage points |
| Inference latency | About 11 ms per task with factor-level explanations (600 workers) |
 
### 8.2 Main Comparison (Table A)
 
<p align="center">
  <img src="docs/screenshots/03_table_A_main_comparison.png" alt="Table A: Main comparison" width="95%">
</p>
<p align="center"><i>Table A. Main comparison on epochs 1–5 (mean ± 95% CI over 20 seeds).</i></p>
 
<p align="center">
  <img src="docs/screenshots/10_fig_comparison.png" alt="NDCG@5 comparison across systems and ablations" width="50%">
</p>
<p align="center"><i>Figure 3. NDCG@5 for baselines, the claims-only control, the full framework, and its ablations.</i></p>
 
### 8.3 Ablation Study (Table B)
 
<p align="center">
  <img src="docs/screenshots/04_table_B_ablation.png" alt="Table B: Ablation study" width="95%">
</p>
<p align="center"><i>Table B. Ablation with weights re-tuned for every variant on separate development seeds.</i></p>
 
> **Note:** The large drop from removing bilateral preferences (−0.131) largely reflects the simulator defining suitability to require preference compatibility. It should not be read as independent evidence for that component.
 
### 8.4 Learning Curve and Profile Adaptation (Table C)
 
<p align="center">
  <img src="docs/screenshots/05_table_C_learning_curve.png" alt="Table C: Learning curve" width="95%">
</p>
<p align="center"><i>Table C. NDCG@5 by epoch (epoch 0 is the cold start; each epoch uses only earlier epochs' outcomes).</i></p>
 
<p align="center">
  <img src="docs/screenshots/11_fig_learning_curve.png" alt="NDCG@5 by epoch" width="50%">
</p>
<p align="center"><i>Figure 4. NDCG@5 by epoch.</i></p>
 
With profile updates, NDCG@5 rises from 0.889 at cold start to 0.908 at epoch 5. Verification helps most at cold start (0.889 against 0.851 without it).
 
### 8.5 Robustness to Claim Inflation (Table D)
 
<p align="center">
  <img src="docs/screenshots/06_table_D_claim_inflation.png" alt="Table D: Sensitivity to claim inflation" width="95%">
</p>
<p align="center"><i>Table D. Sensitivity to claim inflation (10 separate seeds; weights fixed from the default setting).</i></p>
 
<p align="center">
  <img src="docs/screenshots/12_fig_inflation_sweep.png" alt="Sensitivity to the share of workers who inflate claims" width="50%">
</p>
<p align="center"><i>Figure 5. NDCG@5 against the share of workers who inflate their claims.</i></p>
 
The gain from verification grows from +0.013 (no inflation) to +0.027 (60% inflation). The claims-only control falls from 0.871 to 0.832, while the full framework moves only from 0.906 to 0.899.
 
### 8.6 Fairness Analysis (Tables E and F)
 
Group B is given lower verification access by assumption. Group membership is **never** used as a model feature.
 
<p align="center">
  <img src="docs/screenshots/07_table_E_fairness.png" alt="Table E: Fairness" width="95%">
</p>
<p align="center"><i>Table E. Representation of group B in the top-5 and precision by group.</i></p>
 
<p align="center">
  <img src="docs/screenshots/08_table_F_verification_gap.png" alt="Table F: Effect of the verification-access gap" width="85%">
</p>
<p align="center"><i>Table F. Effect of the verification-access gap on representation.</i></p>
 
Verification improves accuracy but can disadvantage workers who cannot readily obtain evidence. The representation gap grows to 8.0 percentage points when group B's verification access falls to 0.20, and vanishes at equal access. Alternative evidence routes (for example, short skill assessments) and routine fairness audits are needed.
 
### 8.7 Stable Two-Sided Assignment (Table G)
 
<p align="center">
  <img src="docs/screenshots/09_table_G_stable_assignment.png" alt="Table G: Two-sided stable assignment" width="95%">
</p>
<p align="center"><i>Table G. Task-proposing deferred acceptance (60 tasks per epoch, epochs 1–5).</i></p>
 
### 8.8 Efficiency
 
| Measure | Value |
|---|---|
| Ranked recommendation with factor-level explanation | 11.3 ms per task (600 workers) |
| Profile update | 0.0035 ms |
| Complete experiment suite | 442 s |
 
Timings depend on hardware and are reported for the single-process Windows host described in [Section 6](#6-environment-and-installation).
 
---
 
## 9. Output
 
**Output 1 – Top-5 worker recommendations with explanations.** The dashboard ranks the five best-fit workers for a task and lists each factor contribution, flags blocking factors, and distinguishes verified skills from merely claimed ones.
 
<p align="center">
  <img src="docs/screenshots/13_dashboard_top5.png" alt="Dashboard: top-5 recommendations with explanations" width="80%">
</p>
<p align="center"><i>Figure 6. Dashboard showing the top-5 workers for a task with factor-level explanations.</i></p>
 
**Output 2 – Feedback form and dynamic profile update.** After a task is completed, the feedback form updates the worker's proficiency immediately using the update rule in Section 1.
 
<p align="center">
  <img src="docs/screenshots/14_dashboard_feedback.png" alt="Dashboard: feedback form updating a worker profile" width="80%">
</p>
<p align="center"><i>Figure 7. Feedback form and the resulting profile update.</i></p>
 
**Headline output (simulation):** NDCG@5 of **0.903** for the full framework, against 0.261–0.792 for the baselines.
 
---
 
## 10. Results and Impact
 
SkillMatch ranks workers more accurately than keyword, semantic, supervised, and preference-only baselines in a controlled simulation, and the advantage over a tuned claims-only control grows as more workers inflate their claims (+0.013 with no inflation, +0.027 at 60%). Each recommendation comes with a factor-level explanation, and profiles adapt as task outcomes arrive.
 
The framework points towards platforms that reward verified, demonstrated capability instead of self-reported claims, while keeping recommendations transparent for both workers and businesses. The fairness analysis also shows that verification can disadvantage workers with limited access to evidence, so alternative evidence routes and routine audits should accompany any deployment.
 
This project serves as a foundation for future work on fair, explainable, and adaptive matching for part-time workforce platforms.
 
> **Results are simulation-based and require validation on real platform data.**
 
---
 
## 11. Limitations
 
1. All results come from a simulator whose assumptions were chosen by the authors (inflation rate, verifier accuracy, definition of suitability). Different assumptions would change the numbers.
2. Verification-quality statistics reflect the assumed verifier accuracy and are consistency checks, not findings.
3. Feedback is attributed equally to every required skill of a task, which is a simplification.
4. The supervised baseline learns from logs of claim-based hires, which are a selected sample.
5. The embedding baseline uses a skill graph rather than a pretrained sentence encoder.
6. Confidence intervals and p-values describe variation across simulation seeds, not real-world uncertainty.
7. Group B's lower verification access is an assumption used to probe fairness, not a measured fact.
8. User trust and explanation faithfulness were not evaluated empirically. Trust requires a user study, and faithfulness is exact for an additive score.
 
**Future work:** validation on real worker–task data, pretrained sentence embeddings in place of the skill graph, a user trust study, and fairness mitigations such as alternative evidence routes.
 
---
 
## 12. Research Paper
 
The full paper is linked here: [RESEARCH PAPER](https://github.com/user-attachments/files/36928280/212224040313-Miniproject-R2-W2A-IEEE-Conf-doc-Review2.2.docx)
 
Every table and figure above can be regenerated from the code. `results/PAPER_RESULTS.md` is produced by `make_report.py` directly from the result CSVs.
 
**Suggested citation**
 
```
D. J., S. M., and M. Y. Y., "Moving From Static, Unverified Skill Matching Toward a
Dynamic and Explainable Framework for Part-Time Workforce Platforms,"
Saveetha Engineering College, Chennai, India.
```
 
---
 
## 13. Articles Published / References
 
1. D. Gale and L. S. Shapley, "College admissions and the stability of marriage," *The American Mathematical Monthly*, vol. 69, no. 1, pp. 9–15, 1962.
2. K. Järvelin and J. Kekäläinen, "Cumulated gain-based evaluation of IR techniques," *ACM Transactions on Information Systems*, vol. 20, no. 4, pp. 422–446, 2002.
3. G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988.
4. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
5. J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *The Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.
6. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. EMNLP-IJCNLP*, 2019, pp. 3982–3992.
7. M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," in *Proc. 22nd ACM SIGKDD*, 2016, pp. 1135–1144.
8. D. Jurafsky and J. H. Martin, "Speech and Language Processing," 3rd ed. draft, Stanford University, ch. 6, 2023.
9. Flask documentation, https://flask.palletsprojects.com
 
---
 
## 14. Authors
 
| Name | Affiliation |
|---|---|
| Dhanalakshmi J, Assistant Professor | Department of Information Technology, Saveetha Engineering College, Chennai, India |
| Shivani M | Department of Computer Science and Engineering, Saveetha Engineering College, Chennai, India |
| Mohammed Yaasir Y | Department of Computer Science and Engineering, Saveetha Engineering College, Chennai, India |
