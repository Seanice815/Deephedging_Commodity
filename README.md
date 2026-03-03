# Deep Hedging (DeepRL + Quant GAN)

This repository provides an experimental deep hedging framework based on DeepRL, plus a Quant GAN module for synthetic time series generation. The implementation is provided as Jupyter notebooks for easy reproduction and experimentation.

## Highlights
- Deep hedging environment and D4PG QRL learner
- Risk-aware objectives: Mean-Std, VaR, CVaR, Mean
- Quant GAN for synthetic data (Pure TCN and C-SVNN)
- Model save/load (`*_actor.pth`, `*_critic.pth`)
- Key GAN fixes: extended receptive field, weight normalization, discriminator channel fix

## Project Structure
- `deeph.ipynb`: main framework implementation
- `deeph copy.ipynb`: fixed version (stability fixes)
- `QUICKSTART.md`: quick start guide
- `USAGE_GUIDE.md`: full usage guide
- `requirements.txt`: dependencies

## Requirements
```bash
pip install -r requirements.txt
```

If you need GPU acceleration, install the appropriate PyTorch build from the official site.

## Quick Start (Minimal Example)

### 1. Prepare data file
Create `market_data.csv`:
```csv
Date,Close,IV
2023-01-01,100.0,0.20
2023-01-02,101.5,0.21
...
```
Notes:
- `Close` is required (price).
- `IV` is optional. If missing, historical volatility will be computed.
- `Date` is optional and not used.

### 2. Run the full example
```python
import torch
import numpy as np
from deeph import (
    HedgingConfig, RealMarketDataLoader, RealDataEnv,
    D4PGQRLearner, PrioritizedReplayBuffer, Trainer
)

# 1. Load data
market_data = RealMarketDataLoader(
    source="market_data.csv",
    price_col="Close",
    compute_rvol=True
)

# 2. Create config and environment
cfg = HedgingConfig()
env = RealDataEnv(cfg=cfg, market=market_data, episode_length=30)
state = env.reset()
state_dim = state.shape[0]

# 3. Create learner and replay buffer
learner = D4PGQRLearner(
    state_dim=state_dim,
    action_dim=1,
    objective_type="mean_std",
    risk_level=1.645,
    device="cpu"
)

buffer = PrioritizedReplayBuffer(
    state_dim=state_dim,
    action_dim=1,
    device="cpu"
)

# 4. Train
trainer = Trainer(
    env=env,
    learner=learner,
    buffer=buffer,
    episodes=200,
    verbose=True
)

results = trainer.train()

# 5. Use the trained model
state = env.reset()
action = learner.act(state, noise_std=0.0)
print(f"Recommended hedge ratio: {action}")
```

### 3. Open the notebook
```bash
jupyter lab
```

## Data Preparation

### CSV format
```csv
Date,Close,IV
2023-01-01,100.0,0.20
2023-01-02,101.5,0.21
...
```
Notes:
- `Date` is optional.
- `Close` is required.
- `IV` is optional; if missing, historical volatility is computed.

### Load from DataFrame
```python
import pandas as pd

df = pd.DataFrame({
    "Close": [100, 101, 102, ...],
    "IV": [0.2, 0.21, 0.19, ...]  # optional
})

market_data = RealMarketDataLoader(
    source=df,
    price_col="Close",
    iv_col="IV",
    compute_rvol=True
)
```

### Data requirements
- Minimum data length: at least 100 trading days recommended
- Data quality: missing values are dropped automatically
- Time order: data should be in chronological order

## Configuration

### HedgingConfig example
```python
cfg = HedgingConfig(
    r=0.05,         # risk-free rate
    q=0.0,          # dividend yield
    dt=1/252,       # time step
    kappa=0.01,     # transaction cost coefficient
    multiplier=100 # contract multiplier
)
```

### Key parameters
| Parameter | Meaning | Default | Typical range |
| --- | --- | --- | --- |
| `r` | risk-free rate | 0.05 | 0.0 - 0.1 |
| `q` | dividend yield | 0.0 | 0.0 - 0.05 |
| `dt` | time step | 1/252 | 1/252 (daily) |
| `kappa` | transaction cost | 0.01 | 0.001 - 0.1 |
| `multiplier` | contract multiplier | 100 | 1 - 1000 |

## Training Deep Hedging Models

### Objective functions
Mean-Std (recommended):
```python
learner = D4PGQRLearner(
    state_dim=state_dim,
    objective_type="mean_std",
    risk_level=1.645
)
```

VaR:
```python
learner = D4PGQRLearner(
    state_dim=state_dim,
    objective_type="var",
    risk_level=0.05
)
```

CVaR:
```python
learner = D4PGQRLearner(
    state_dim=state_dim,
    objective_type="cvar",
    risk_level=0.05
)
```

Mean only (risk-neutral):
```python
learner = D4PGQRLearner(
    state_dim=state_dim,
    objective_type="mean"
)
```

### Training parameters
```python
trainer = Trainer(
    env=env,
    learner=learner,
    buffer=buffer,
    episodes=200,
    batch_size=64,
    start_steps=500,
    explore_noise=0.2,
    update_every=1,
    verbose=True
)
```

Suggested ranges:
- `episodes`: 200-1000
- `batch_size`: 64-256
- `start_steps`: 500-2000
- `explore_noise`: 0.1-0.3

### Monitor training
```python
results = trainer.train()
# results contains:
# - rewards: episode rewards
# - loss: loss logs (actor_loss, critic_loss, utility)
```

## Quant GAN (Synthetic Data)

### Overview
Quant GAN is a TCN-based time series generator that:
- Captures long-range dependencies (e.g., volatility clustering)
- Generates realistic time series distributions
- Supports Pure TCN and C-SVNN modes

### Prepare training data
```python
import numpy as np

prices = market_data.prices
log_returns = np.diff(np.log(prices))

seq_len = 127
N = len(log_returns) - seq_len + 1
sequences = np.array([log_returns[i:i+seq_len] for i in range(N)])

# C-SVNN mode: add volatility feature
if use_c_svnn:
    sigmas = market_data.sigma
    sigma_sequences = np.array([sigmas[i:i+seq_len] for i in range(N)])
    sequences = np.stack([sequences, sigma_sequences], axis=-1)
```

### Configure Quant GAN
Pure TCN:
```python
from deeph import TimeSeriesGANConfig, TimeSeriesGAN

gan_cfg = TimeSeriesGANConfig(
    seq_len=127,
    feature_dim=1,
    latent_dim=3,
    g_hidden=80,
    d_hidden=80,
    g_lr=2e-4,
    d_lr=2e-4,
    batch_size=64,
    n_epochs=2000,
    device="cpu",
    model_type="pure_tcn"
)
```

C-SVNN:
```python
gan_cfg = TimeSeriesGANConfig(
    seq_len=127,
    feature_dim=2,
    latent_dim=3,
    g_hidden=50,
    d_hidden=80,
    g_lr=2e-4,
    d_lr=2e-4,
    batch_size=64,
    n_epochs=2000,
    device="cpu",
    model_type="c_svnn"
)
```

### Train and sample
```python
gan = TimeSeriesGAN(gan_cfg)
gan.train(real_series=sequences)

n_samples = 100
synthetic_sequences = gan.sample(n_samples=n_samples)

if gan_cfg.feature_dim == 1:
    initial_price = 100.0
    synthetic_prices = initial_price * np.exp(np.cumsum(synthetic_sequences, axis=1))
```

### Use GAN data for hedging training
```python
synthetic_market = RealMarketDataLoader.from_gan(gan=gan, n_paths=100)
env = RealDataEnv(cfg=cfg, market=synthetic_market, episode_length=30)
trainer = Trainer(env=env, learner=learner, buffer=buffer, episodes=200)
results = trainer.train()
```

### Key fixes included
1. Receptive field expansion: added dilation=64, receptive field 128 > 127
2. Weight normalization for stable training
3. Discriminator channel fix with `cfg.feature_dim` for C-SVNN

## Evaluation and Usage

### Evaluate model
```python
def evaluate(learner, env, n_episodes=10):
    total_rewards = []
    total_costs = []
    for _ in range(n_episodes):
        state = env.reset()
        episode_reward = 0
        episode_cost = 0
        done = False
        while not done:
            action = learner.act(state, noise_std=0.0)
            state, reward, done, info = env.step(action)
            episode_reward += reward
            episode_cost += info.get("trade_cost", 0)
        total_rewards.append(episode_reward)
        total_costs.append(episode_cost)
    return {
        "mean_reward": np.mean(total_rewards),
        "std_reward": np.std(total_rewards),
        "mean_cost": np.mean(total_costs),
        "sharpe_ratio": np.mean(total_rewards) / (np.std(total_rewards) + 1e-8)
    }
```

### Save and load models
```python
trainer.save_models("checkpoints/my_model")
trainer.load_models("checkpoints/my_model")
```

### Online usage
```python
state = env.reset()
action = learner.act(state, noise_std=0.0)
next_state, reward, done, info = env.step(action)
```

## FAQ

**How to choose objective?**
- Default: `mean_std`
- Risk-averse: `var` or `cvar`
- Risk-neutral: `mean`

**How long does training take?**
- Depends on data size, episodes, and device
- 200 episodes typically takes minutes to tens of minutes

**How to check convergence?**
- Reward trend should rise and stabilize
- Loss should decrease and stabilize
- Sharpe ratio should improve

**Quant GAN unstable?**
- Ensure fixed version with weight normalization
- Verify preprocessing
- Adjust learning rate (default 2e-4)
- Increase epochs

**How to choose seq_len?**
- Quant GAN default: 127 (paper setting)
- Hedging episode length: 30-60 days
- Ensure GAN seq_len >= environment episode_length

**Data format?**
- CSV needs at least a price column (e.g., `Close`)
- `Date` is optional
- Volatility column is optional

## References
- "Quant GANs: Deep Generation of Financial Time Series" (Wiese et al., 2019)
- "Gamma-Vega Hedging" (related hedging literature)

## License
No license is specified yet. Add a `LICENSE` file if you plan to open-source the project.

