# Meta-Learning Reinforcement Learning for Crypto-Return Prediction

Implementation of the Meta-RL-Crypto approach for cryptocurrency trading using meta-learning and reinforcement learning.

## Project Structure

```
RL-Project/
├── requirements.txt
├── README.md
├── data/
│   └── (crypto data will be downloaded here)
├── src/
│   ├── __init__.py
│   ├── environment.py          # Crypto trading environment
│   ├── networks.py             # Transformer-based Actor, Judge, Meta-judge networks
│   ├── meta_learning.py        # Meta-learning components
│   ├── agent.py                # Main agent with closed-loop system
│   └── utils.py                # Data loading and utilities
├── train.py                    # Training script
├── evaluate.py                 # Evaluation script
└── results/                    # Results and visualizations

```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training
```bash
python train.py
```

### Evaluation
```bash
python evaluate.py
```

## Approach

This implementation includes:
- **Actor**: Transformer-based policy network for trading decisions
- **Judge**: Network for evaluating trading performance
- **Meta-judge**: Adaptive evaluation criteria refinement
- **Meta-learning**: Model-Agnostic Meta-Learning (MAML) for fast adaptation
- **Closed-loop system**: Self-improving mechanism

## Results

Results will be saved in the `results/` directory including:
- Training curves
- Performance metrics (Sharpe ratio, cumulative returns, etc.)
- Trading visualization

