# ECE 567 Reinforcement Learning Projects

Two projects live here:

| Folder | What it is |
|---|---|
| [`adaptive-mappo/`](adaptive-mappo/) | **Adaptive MAPPO**: multi-agent PPO with a learned blend of the team critic and each agent's own critic. [Paper (PDF)](EECS567_Phase2%20(2).pdf) |
| [`mqe-release/`](mqe-release/) | **MQE reproduction**: Table 4 of *Multistep Quasimetric Learning for Scalable Goal-Conditioned RL* (ICLR 2026) |

---

## Adaptive MAPPO

**The problem.** In cooperative multi-agent RL there is a choice of critic. MAPPO gives the critic the
whole team's state: it understands teamwork, but its signal is noisy for any single agent ("did we
win because of me?"). IPPO gives each agent a critic over its own view. In our baselines neither wins
everywhere: they trade places from task to task, and even within one training run.

**The idea.** Let each task find its own mix. Every agent's value target is a blend

```
V_mix = α · V_global + (1 − α) · V_local
```

where α is learned. `AdaptiveAlphaNetwork` (`algorithms/adaptive_mappo.py`) computes α as a sigmoid
over features of the two critics: `global`, `local`, `disagree`, `team_var`, `risk` and `ratio`
(any subset can be ablated in `conf/algorithm/adaptive_mappo.yaml`). Features are normalized against
the team critic's batch statistics, so they mean the same thing on tasks whose rewards are on very
different scales, while the blend itself uses the raw values so the PPO target stays on the reward's
real scale. The mean α is logged during training so you can watch the mix evolve.
`scheduled_mappo.py` adds a fixed schedule (for example linear from MAPPO to IPPO) for comparison.

Built on [BenchMARL](https://github.com/facebookresearch/BenchMARL) / TorchRL.

**Experiments.** Adaptive MAPPO against pure MAPPO (α = 1), pure IPPO (α = 0) and three fixed
blends (α = 0.25, 0.5, 0.75), on two PettingZoo tasks (Multiwalker, Simple World Comm) and two VMAS
tasks (Navigation, Balance): 6 methods × 4 tasks × 3 seeds = **72 runs** of 3M frames each, on the
University of Michigan Great Lakes cluster.

**Results.**
- **Best on Multiwalker and Navigation.** On Multiwalker, the late-training drop from peak reward is
  **21% for Adaptive MAPPO vs 49% for MAPPO**.
- **Third on Balance**, where α simply converges to pure MAPPO.
- **Last on Simple World Comm**, a communication task where α wandered and a low fixed α did best.

**Next.** Give α the agents' observations, not just the two critic values; check whether speakers
and listeners need different α on communication tasks; test harder coordination benchmarks with more
agents, where a team critic gets noisier.

**Running it.**

```bash
cd adaptive-mappo
pip install -r requirements.txt              # or: bash setup_env.sh

python train.py --algo mappo --seed 0        # baseline MAPPO
python train.py --algo adaptive --seed 0     # learned α, all features
python train.py --algo adaptive --seed 0 --features global,local,disagree   # feature ablation
python train.py --algo scheduled --seed 0 --alpha_schedule linear --alpha_start 1.0 --alpha_end 0.0

# Slurm array over seeds (SLURM_ARRAY_TASK_ID = seed)
ALGO=adaptive ENV=navigation sbatch slurm/run_experiment.sh
python aggregate_results.py                  # combine runs into the summary tables
```

---

## MQE reproduction

Reproducing Table 4 of **"Multistep Quasimetric Learning for Scalable Goal-Conditioned RL"** (ICLR 2026)

---

## GitHub

```
https://github.com/Mack-26/RLProject.git
```

---

## Great Lakes Setup

**Repo location:**
```
~/RLProject/mqe-release/
```

**Conda environment:** `mqe` (Python 3.10)
```bash
conda activate mqe
```

<!-- **Dataset location:**
```
~/ogbench_data/visual-cube-triple-play-v0.npz       (~4.8 GB, train)
~/ogbench_data/visual-cube-triple-play-v0-val.npz   (val)
``` -->

**Logs output:**
```
~/RLProject/mqe-release/logs/mqe_vct_<jobid>_<seed>.out
~/RLProject/mqe-release/logs/mqe_vct_<jobid>_<seed>.err
```

---

## Slurm Account

| Account | GPU limit | Max walltime | Notes |
|---------|-----------|-------------|-------|
| `ece567w26_class` | 1 GPU at a time | 8:00:00 | Use this for class project |

---

## Running Jobs

**First time only — download dataset:**
```bash
conda activate mqe
python ~/RLProject/mqe-release/download_dataset.py --dataset_dir ~/ogbench_data
```

**Submit all 4 seeds (Sample Script):**
```bash
cd ~/RLProject/mqe-release
mkdir -p logs
sbatch run_mqe_visual_cube_triple_play.sh
```

Seeds run sequentially due to 1 GPU limit on class account. Total runtime ~30h.

**Submit a single seed (for testing):**
```bash
sbatch --export=SEED=0 --array=0 run_mqe_visual_cube_triple_play.sh
```

---

## Monitoring Jobs

```bash
squeue -u <username>          # running/pending jobs
sacct -u <username>          # completed job history
scancel <jobid>             # cancel a job
```

---

## Getting Results

After all 4 seeds finish:
```bash
conda activate mqe
python ~/RLProject/mqe-release/aggregate_results.py
```

Prints mean ± stderr across seeds. Target: **19.8 ± 0.9%**

---

## Key Files

| File | Purpose |
|------|---------|
| `mqe-release/impls/agents/mqe.py` | MQE agent (bug fix: `use_latent=False` in `get_config()`) |
| `mqe-release/impls/main.py` | Training entry point |
| `mqe-release/run_mqe_visual_cube_triple_play.sh` | SLURM job script |
| `mqe-release/setup_greatlakes.sh` | One-time env setup (already done) |
| `mqe-release/download_dataset.py` | Dataset download (already done) |
| `mqe-release/aggregate_results.py` | Parse eval CSVs → mean ± stderr |

---

## Key Hyperparameters (visual-cube-triple-play)

| Param | Value |
|-------|-------|
| encoder | impala_small |
| latent_dim | 512 |
| batch_size | 256 |
| discount (γ) | 0.995 |
| lambda (λ) | 0.95 |
| next_state_sample (p) | 0.1 |
| alpha (BC coeff) | 3.0 |
| p_aug | 0.5 |
| train_steps | 500,000 |
| eval_episodes | 50 |

---

## Updating Code

**Mac → push:**
```bash
cd "/Users/mananarora/Desktop/Manan/ECE 567 - Reinforcement Learning/RLProject"
git add .
git commit -m "your message"
git push
```

**Great Lakes → pull:**
```bash
cd ~/RLProject && git pull
```
