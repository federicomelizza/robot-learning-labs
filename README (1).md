# Robot Learning — Reinforcement Learning Labs

Portfolio of three lab assignments from the *Robot Learning* course (MSc in Mechatronic Engineering, Politecnico di Torino, 2026). All experiments use the CartPole family of environments (plus LunarLander) to study how classic control and modern reinforcement learning (RL) methods behave, and *why*.

The focus of each lab was not only to make the algorithms work, but to run controlled experiments (multiple seeds, hyperparameter sweeps, ablations) and to explain the results with physical and algorithmic hypotheses.

> **Note:** the course starter code and the assignment templates are not included here. This repository only describes my methods, experiments and results.

## Overview

| Lab | Topic | Methods | Main takeaway |
| :-- | :-- | :-- | :-- |
| 1 | Control vs. RL on CartPole | LQR, REINFORCE, custom reward design | LQR is optimal near the linearization point; RL is flexible but highly seed-dependent |
| 2 | Value-based and policy-gradient RL | Tabular Q-learning (ε-greedy, GLIE), REINFORCE with baselines | Exploration (schedule or optimistic initialization) and variance reduction decide whether training works at all |
| 3 | Actor-critic methods | PPO vs. SAC (Stable-Baselines3), hyperparameter sweeps, LunarLander | On a simple task PPO is faster and more stable; on a harder one the gap in reward shrinks into the noise, while SAC stays ~17× slower in wall-clock time |

**Tech stack:** Python, PyTorch, Gymnasium, Stable-Baselines3, NumPy, Matplotlib, Jupyter.

---

## Lab 1 — LQR and policy-gradient control of a CartPole

**Goal.** Compare a model-based controller (LQR) with a simple policy-gradient agent on the same system, and learn how the reward function shapes behavior.

**What I did**
- Analyzed an LQR baseline on the linearized CartPole: state convergence, settling time and the effect of the control-weight matrix *R* on the applied force.
- Trained a REINFORCE agent, studied the effect of the learning rate, the episode length and the repeatability of training over many runs.
- Designed three custom reward functions: balance near the center, balance at an arbitrary position *x₀*, and a **sweeping behavior** where the cart moves from one side of the track to the other while balancing the pole.

**Key results**
- With LQR, all four states settle within ±0.003 after 263 timesteps in the worst case among the 30 initial conditions tested; the pole is the fast unstable mode, so the cart first moves the "wrong" way to recover the angle.
- A larger *R* gives smaller but slower control forces; the dependence is inverse but not proportional, because an open-loop unstable plant always needs a minimum feedback gain.
- REINFORCE: only the learning rate 1e-2 gave stable learning (the smaller values did not learn within 500 episodes, 1e-1 oscillated). The best policy, trained on 200-step episodes, reached an average of **498/500** when tested for 500 steps, since the policy only depends on the state.
- Repeating training with identical hyperparameters gave test rewards between **125 and 500**, which shows why single runs cannot support a comparison between RL algorithms.
- The sweep reward (velocity tracking with a speed profile, edge bonus with a direction flag, survival bonus and failure penalty) produced a cart that crosses the track at a peak speed of about **1.66 m/s**. Over 30 training runs, 20% failed before the end of the episode.

**What I learned.** Designing a reward is similar to designing *Q* and *R* in LQR, but without guarantees; LQR is the better choice when a good linear model is available, RL when the dynamics are nonlinear or the objective is not quadratic.

---

## Lab 2 — Tabular Q-learning and REINFORCE

**Goal.** Implement two foundational RL algorithms from scratch and understand their exploration and variance issues.

**What I did**
- Implemented **tabular Q-learning** on a discretized CartPole (16⁴ states) and compared a constant ε = 0.2 with a **GLIE schedule** ε_k = b/(b+k), with b = 2222 so that ε = 0.1 at episode 20 000.
- Computed and plotted the **value function heatmap** V(s) = max_a Q(s,a), averaged over the velocities.
- Tested the effect of **Q-value initialization** with ε = 0 (zero vs. optimistic value of 50).
- Implemented **REINFORCE with a continuous Gaussian policy** (σ² = 5, one hidden layer of 64 units) in three variants: no baseline, constant baseline, and normalized returns, with 10 runs of 1000 episodes each.

**Key results**
- The constant ε learned faster at the start, while GLIE reached slightly higher peaks later (both around 300 steps of average return after 20 000 episodes), so there is no clear winner with one run per schedule.
- The value heatmaps show a single high-value region around the centered, upright state, decaying towards the angle and track limits, as expected from the discounted survival return.
- With ε = 0 and zero initialization the agent **never learns** (every episode lasts exactly 9 steps, since the first tried action stays greedy forever). With optimistic initialization at 50 (the upper bound 1/(1−γ)) exploration is forced by the values themselves and the agent reaches an average return of about 395 at its best.
- REINFORCE: the share of runs that failed to learn (average reward below 30 at the end) was **6/10 without baseline, 1/10 with a constant baseline and 0/10 with normalized returns**. The baseline does not change the expected gradient but strongly reduces its variance.

**What I learned.** Exploration can come from the policy (ε-greedy) or from the initialization of the values, and policy-gradient methods are only as reliable as their variance reduction. I also discussed why Q-learning breaks with continuous actions (the max over actions) while policy gradient does not.

---

## Lab 3 — Actor-critic methods: PPO vs. SAC

**Goal.** Compare PPO (on-policy) and SAC (off-policy, maximum entropy) with Stable-Baselines3 on continuous-action control, and study their sensitivity to hyperparameters.

**What I did**
- Trained PPO and SAC on a continuous-action CartPole with **3 seeds each**, evaluating mean ± std learning curves against both timesteps and wall-clock time, and the final reward over 100 evaluation episodes.
- Ran **hyperparameter sweeps** (3 values × 3 seeds each): PPO (`learning_rate`, `n_steps`, `clip_range`) and SAC (`tau`, `learning_rate`, `ent_coef`).
- Repeated the comparison on **LunarLander-v3** (continuous), with 300k timesteps per run.

**Key results**

| Environment | Algorithm | Final reward | Training time |
| :-- | :-- | :-: | :-: |
| CartPole (50k steps) | PPO | 500.0 ± 0.0 | 33 s |
| CartPole (50k steps) | SAC | 458.3 ± 34.8 | 606 s |
| LunarLander (300k steps) | PPO | 113.3 ± 75.3 | 457 s |
| LunarLander (300k steps) | SAC | 182.0 ± 74.9 | 7815 s |

- On CartPole, SAC learns faster at the beginning (off-policy data reuse, entropy-driven exploration) but has a plateau and a collapse during training, while PPO improves steadily and is reproducible. SAC is about **18× slower** per step.
- Sweeps: PPO is mostly sensitive to the learning rate and to very short rollouts (`n_steps = 512` makes it unstable), and barely to `clip_range`. SAC is sensitive to all three parameters, especially `tau` (0.001 gives only ~138 reward, since the target critics are updated too slowly) and to a too small entropy coefficient (0.01 makes the policy greedy too early). Overall PPO was **more robust to bad choices**.
- On LunarLander the ranking in the mean reward reverses, but with 3 seeds the difference (~69 points) is smaller than the seed-to-seed standard deviation, so it is not statistically clear. The variance grows for both algorithms and the time ratio stays at about 17×.

**What I learned.** Sample efficiency and wall-clock efficiency are different things: SAC makes sense when environment samples are expensive (e.g. a real robot), PPO when simulation is cheap. All the explanations I give in the reports are hypotheses consistent with the curves, and I state explicitly where more seeds or tuning would be needed to confirm them.

![PPO vs SAC on ContinuousCartPole](figures/compare_ContinuousCartPole-v0.png)
![PPO vs SAC on LunarLander](figures/compare_LunarLander-v3.png)

---

## About the approach

- Results are always reported as mean ± std over several seeds, and conclusions are limited to what the sample size supports.
- Each question is answered with a result first and then a physical or algorithmic explanation.
- Every hypothesis that I did not test directly is labeled as such.

## Contact

Federico Melizza — MSc student in Mechatronic Engineering, Politecnico di Torino
Email: federico.melizza@studenti.polito.it
