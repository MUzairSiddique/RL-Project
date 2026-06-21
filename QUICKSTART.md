# Quick Start Guide

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Project

### Step 1: Train the Model

Train the Meta-RL-Crypto agent:
```bash
python train.py
```

This will:
- Download BTC-USD data (2 years of historical data)
- Preprocess the data with technical indicators
- Train the agent with the closed-loop Actor-Judge-Meta-judge system
- Save the best model and training results to `results/training_YYYYMMDD_HHMMSS/`

Training typically takes 10-30 minutes depending on your hardware.

### Step 2: Evaluate the Model

Evaluate the trained model:
```bash
python evaluate.py
```

This will:
- Load the best trained model
- Evaluate on the test set
- Compare with baselines (Buy & Hold, Random)
- Generate evaluation plots and metrics

## Understanding the Output

### Training Output
- **Portfolio Return**: Total return on the portfolio
- **Sharpe Ratio**: Risk-adjusted return metric
- **Max Drawdown**: Maximum peak-to-trough decline
- **Losses**: Actor, Judge, and Meta-judge network losses

### Evaluation Metrics
- **Portfolio Return**: Final return on test set
- **Sharpe Ratio**: Annualized Sharpe ratio
- **Max Drawdown**: Maximum drawdown percentage
- **Action Distribution**: Frequency of Hold/Buy/Sell actions

## Project Structure

- `src/environment.py`: Crypto trading environment (Gym-style)
- `src/networks.py`: Transformer-based Actor, Judge, Meta-judge networks
- `src/agent.py`: Main agent with closed-loop system
- `src/meta_learning.py`: Meta-learning components (MAML)
- `src/utils.py`: Data loading and preprocessing utilities
- `train.py`: Training script
- `evaluate.py`: Evaluation script

## Customization

### Change Crypto Symbol
Edit `train.py` and `evaluate.py`:
```python
df = download_crypto_data(symbol="ETH-USD", period="2y")  # Change to ETH or other
```

### Adjust Training Parameters
Edit `train.py`:
```python
n_episodes = 100  # Number of training episodes
lookback = 30     # Lookback window size
```

### Modify Network Architecture
Edit `src/agent.py`:
```python
agent = MetaRLCryptoAgent(
    input_dim=input_dim,
    lookback=lookback,
    device=device,
    lr=3e-4,        # Learning rate
    gamma=0.99,     # Discount factor
    eps_clip=0.2     # PPO clipping parameter
)
```

## Troubleshooting

### Out of Memory
- Reduce `lookback` window size
- Reduce batch size in training
- Use CPU instead of GPU

### Poor Performance
- Increase training episodes
- Adjust learning rates
- Try different crypto symbols or time periods
- Check data quality

### Import Errors
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+ recommended)

