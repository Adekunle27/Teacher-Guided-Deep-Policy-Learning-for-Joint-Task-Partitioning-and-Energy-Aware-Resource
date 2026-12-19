# Teacher-guided policy learning for task partitioning in heterogeneous multi-tier MEC

Code, data and result files for the paper _"Teacher-Guided Deep Policy Learning for Joint Task Partitioning and Energy-Aware Resource Allocation in Heterogeneous Multi-Tier Mobile Edge Computing"_.
Pure NumPy/SciPy/pandas/matplotlib; no GPU; single CPU core is enough.

## Contents

| File                                                   | Purpose                                                                                                                                          |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `environment_v2.py`                                    | MEC simulator: 3GPP/ITU UMi NLOS path loss, -174 dBm/Hz noise, device-based co-channel interference, latency (max of three tiers), device energy |
| `run_experiments.py`                                   | sequential per-device MDP, NumPy DQN (plain-DQN baseline), tabular Q-learning, GA, simple baselines                                              |
| `imitation.py`                                         | teacher (coordinate descent) data generation, student training                                                                                   |
| `dagger.py`                                            | policy averaging, completion-time safety mask (`choose`), DAgger helper (not used in the paper's results)                                        |
| `run_final.py`                                         | final evaluation of the teacher-guided policy against baselines on held-out layouts                                                              |
| `ablation_components.py`                               | component ablations (mask, ensemble, features, data size)                                                                                        |
| `gamma_test.py`                                        | discount-factor / reward-design check for the plain DQN (validation instances)                                                                   |
| `make_final_tables2.py`, `figs_*.py`, `make_tables.py` | tables and figures                                                                                                                               |
| `data/`                                                | teacher demonstrations (`.npz`) per setting                                                                                                      |
| `results4/`                                            | raw per-seed result CSVs used in the paper (columns: algorithm, scenario, seed, latency_ms, energy_mj, cost)                                     |

## Quick start

```bash
pip install -r requirements.txt
python sanity_check.py            # what simple policies give under the model
python make_final_tables2.py      # rebuilds tables/ and figs/sweeps.png from results4/
python figs_data.py               # figures that only need results4/
```

## Reproduce the experiments (default setting)

```bash
# 1. teacher demonstrations (about 1-2 min per 40 instances)
python imitation.py gen --n 40 --offset 0  --out data/u_def_0.npz
python imitation.py gen --n 40 --offset 40 --out data/u_def_40.npz
# 2. proposed policy + baselines on 20 held-out test layouts, 5 seeds
python run_final.py --data data/u_def_0.npz data/u_def_40.npz --label default --seeds 5 --no_teacher --out results4/F_default.csv
python run_final.py --data data/u_def_0.npz --label default --seeds 0 --out results4/F_default_opt.csv   # per-instance optimiser reference
# 3. plain DQN baseline (about 90 s per seed)
python run_experiments.py --scenarios 2 --seeds 5 --episodes 1500 --upd 1 --batch 128 --n_eval_layouts 20 --test_base 30000 \
       --baselines bestfixed --variants dqn_own --out results4/F_dqn.csv
# 4. ablations and figures
python ablation_components.py --variants "Full (ens=3, mask, features)" "No safety mask" "Single network" --out results4/A_comp1.csv
python ablation_components.py --variants "No engineered features" "20 demo instances" "40 demo instances" --out results4/A_comp2.csv
python figs_behavior.py; python figs_curve.py; python gamma_test.py own 0.0
```

Sweeps: add `--set c_edge=5e9` / `c_edge=40e9` / `B=0.5e6` / `B=8e6` or `--N 20` / `--N 75` to both `imitation.py gen` and `run_final.py`.
Reward weights: `--w1 0.9` or `--w1 0.1` (use `--kappa 8` for `--w1 0.1`).

## Evaluation protocol

Layout seeds: training 100000+ (DQN) / 200000+ (teacher data); calibration 5000+; tuning 6000+; validation 7000+; test 30000+ (20 layouts x 2 task draws). Cost = w1*T/T_ref + w2*E_ref-normalised energy, with T_ref/E_ref from a uniformly random policy on the calibration layouts.

## Citation
