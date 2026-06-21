"""
Training script for Meta-RL-Crypto
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime

from src.utils import download_crypto_data, preprocess_data, split_data, create_tasks
from src.environment import CryptoTradingEnv
from src.agent import MetaRLCryptoAgent


def calculate_sharpe_ratio(returns: np.ndarray) -> float:
    """Calculate Sharpe ratio"""
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    return np.mean(returns) / (returns.std() + 1e-8) * np.sqrt(252)  # Annualized


def calculate_max_drawdown(portfolio_values: np.ndarray) -> float:
    """Calculate maximum drawdown"""
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - peak) / peak
    return np.min(drawdown)


def train():
    """Main training function"""
    # Set random seeds
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f'results/training_{timestamp}'
    os.makedirs(results_dir, exist_ok=True)
    
    # Download and preprocess data
    print("Loading data...")
    try:
        df = download_crypto_data(symbol="BTC-USD", period="2y")
    except Exception as e:
        print(f"Error downloading 2y data: {e}")
        print("Trying with 1y period...")
        df = download_crypto_data(symbol="BTC-USD", period="1y")
    
    lookback = 30
    features, returns = preprocess_data(df, lookback=lookback)
    
    # Split data
    train_features, train_returns, val_features, val_returns, test_features, test_returns = \
        split_data(features, returns, train_ratio=0.7, val_ratio=0.15)
    
    print(f"Train samples: {len(train_features)}")
    print(f"Val samples: {len(val_features)}")
    print(f"Test samples: {len(test_features)}")
    
    # Create training environment
    input_dim = features.shape[-1]
    env = CryptoTradingEnv(train_features, train_returns, initial_balance=10000.0)
    
    # Initialize agent
    agent = MetaRLCryptoAgent(
        input_dim=input_dim,
        lookback=lookback,
        device=device,
        lr=3e-4,
        gamma=0.99,
        eps_clip=0.2
    )
    
    # Training parameters
    n_episodes = 100
    eval_interval = 10
    
    # Training history
    history = {
        'episode': [],
        'portfolio_return': [],
        'actor_loss': [],
        'judge_loss': [],
        'meta_judge_loss': [],
        'sharpe_ratio': [],
        'max_drawdown': [],
        'current_role': []
    }
    
    print("\nStarting training...")
    print("=" * 50)
    
    best_val_return = -np.inf
    
    for episode in tqdm(range(n_episodes), desc="Training"):
        # Train one episode (meta-learning tasks created automatically)
        metrics = agent.train_step(env, meta_tasks=None)
        
        # Record metrics
        history['episode'].append(episode)
        history['portfolio_return'].append(metrics['portfolio_return'])
        history['actor_loss'].append(metrics['actor_loss'])
        history['judge_loss'].append(metrics['judge_loss'])
        history['meta_judge_loss'].append(metrics['meta_judge_loss'])
        if 'current_role' in metrics:
            history['current_role'].append(metrics['current_role'])
        
        # Evaluation
        if (episode + 1) % eval_interval == 0:
            # Evaluate on validation set
            val_env = CryptoTradingEnv(val_features, val_returns, initial_balance=10000.0)
            state = val_env.reset()
            done = False
            val_returns_list = []
            
            agent.actor.eval()
            with torch.no_grad():
                while not done:
                    action, _, _ = agent.select_action(state, training=False)
                    state, reward, done, info = val_env.step(action)
                    val_returns_list.append(reward)
            
            val_portfolio_return = val_env.get_portfolio_return()
            val_sharpe = calculate_sharpe_ratio(np.array(val_returns_list))
            val_drawdown = calculate_max_drawdown(np.array(val_env.portfolio_history))
            
            history['sharpe_ratio'].append(val_sharpe)
            history['max_drawdown'].append(val_drawdown)
            
            agent.actor.train()
            
            print(f"\nEpisode {episode + 1}/{n_episodes}")
            print(f"  Train Return: {metrics['portfolio_return']:.4f}")
            print(f"  Val Return: {val_portfolio_return:.4f}")
            print(f"  Val Sharpe: {val_sharpe:.4f}")
            print(f"  Val Max Drawdown: {val_drawdown:.4f}")
            if 'current_role' in metrics:
                print(f"  Active Role: {metrics['current_role']}")
            
            # Save best model
            if val_portfolio_return > best_val_return:
                best_val_return = val_portfolio_return
                torch.save({
                    'actor': agent.actor.state_dict(),
                    'judge': agent.judge.state_dict(),
                    'meta_judge': agent.meta_judge.state_dict(),
                    'episode': episode,
                    'val_return': val_portfolio_return
                }, os.path.join(results_dir, 'best_model.pth'))
                print(f"  ✓ Saved best model (Val Return: {val_portfolio_return:.4f})")
    
    # Final evaluation on test set
    print("\n" + "=" * 50)
    print("Final Evaluation on Test Set")
    print("=" * 50)
    
    test_env = CryptoTradingEnv(test_features, test_returns, initial_balance=10000.0)
    state = test_env.reset()
    done = False
    test_returns_list = []
    
    # Load best model
    checkpoint = torch.load(os.path.join(results_dir, 'best_model.pth'), weights_only=False)
    agent.actor.load_state_dict(checkpoint['actor'])
    agent.judge.load_state_dict(checkpoint['judge'])
    agent.meta_judge.load_state_dict(checkpoint['meta_judge'])
    
    agent.actor.eval()
    with torch.no_grad():
        while not done:
            action, _, _ = agent.select_action(state, training=False)
            state, reward, done, info = test_env.step(action)
            test_returns_list.append(reward)
    
    test_portfolio_return = test_env.get_portfolio_return()
    test_sharpe = calculate_sharpe_ratio(np.array(test_returns_list))
    test_drawdown = calculate_max_drawdown(np.array(test_env.portfolio_history))
    
    print(f"Test Portfolio Return: {test_portfolio_return:.4f}")
    print(f"Test Sharpe Ratio: {test_sharpe:.4f}")
    print(f"Test Max Drawdown: {test_drawdown:.4f}")
    
    # Save results
    results = {
        'test_portfolio_return': float(test_portfolio_return),
        'test_sharpe_ratio': float(test_sharpe),
        'test_max_drawdown': float(test_drawdown),
        'training_history': {
            k: [float(x) if isinstance(x, (int, float)) else str(x) for x in v] 
            for k, v in history.items()
        }
    }
    
    with open(os.path.join(results_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot results
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Portfolio return
    axes[0, 0].plot(history['episode'], history['portfolio_return'])
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Portfolio Return')
    axes[0, 0].set_title('Training Portfolio Return')
    axes[0, 0].grid(True)
    
    # Losses
    axes[0, 1].plot(history['episode'], history['actor_loss'], label='Actor Loss')
    axes[0, 1].plot(history['episode'], history['judge_loss'], label='Judge Loss')
    axes[0, 1].plot(history['episode'], history['meta_judge_loss'], label='Meta-Judge Loss')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Training Losses')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Sharpe ratio
    if len(history['sharpe_ratio']) > 0:
        eval_episodes = [i * eval_interval for i in range(len(history['sharpe_ratio']))]
        axes[1, 0].plot(eval_episodes, history['sharpe_ratio'])
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Sharpe Ratio')
        axes[1, 0].set_title('Validation Sharpe Ratio')
        axes[1, 0].grid(True)
    
    # Portfolio value over time (test set)
    axes[1, 1].plot(test_env.portfolio_history)
    axes[1, 1].set_xlabel('Time Step')
    axes[1, 1].set_ylabel('Portfolio Value')
    axes[1, 1].set_title('Test Set Portfolio Value')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'training_results.png'), dpi=300, bbox_inches='tight')
    print(f"\nResults saved to {results_dir}/")
    
    return results


if __name__ == "__main__":
    train()

