"""
Evaluation script for Meta-RL-Crypto with Explainability Framework visualizations
"""
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import json
import glob
from typing import Dict, List, Tuple

from src.utils import download_crypto_data, preprocess_data, split_data
from src.environment import CryptoTradingEnv
from src.agent import MetaRLCryptoAgent


def calculate_sharpe_ratio(returns: np.ndarray) -> float:
    """Calculate Sharpe ratio"""
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    return np.mean(returns) / (returns.std() + 1e-8) * np.sqrt(252)


def calculate_max_drawdown(portfolio_values: np.ndarray) -> float:
    """Calculate maximum drawdown"""
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - peak) / peak
    return np.min(drawdown)


def evaluate_model(model_path: str, test_features: np.ndarray, 
                    test_returns: np.ndarray, input_dim: int, 
                    lookback: int, device: str = 'cpu') -> Dict:
    """
    Evaluate a trained model and collect explainability metrics
    
    Args:
        model_path: Path to saved model
        test_features: Test features
        test_returns: Test returns
        input_dim: Input dimension
        lookback: Lookback window
        device: Device to run on
    
    Returns:
        Dictionary with evaluation and explainability metrics
    """
    # Initialize agent
    agent = MetaRLCryptoAgent(
        input_dim=input_dim,
        lookback=lookback,
        device=device
    )
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    agent.actor.load_state_dict(checkpoint['actor'])
    agent.judge.load_state_dict(checkpoint['judge'])
    agent.meta_judge.load_state_dict(checkpoint['meta_judge'])
    
    # Create test environment
    test_env = CryptoTradingEnv(test_features, test_returns, initial_balance=10000.0)
    state = test_env.reset()
    done = False
    
    actions_taken = []
    rewards_received = []
    
    # Explainability logging buffers
    attention_maps = []  # Self-attention weights from actor
    decision_attributions = []  # Saliency maps
    judge_decompositions = []  # 3 judge components
    meta_judge_adjustments = []  # Meta-judge adjustments
    states_history = []
    
    agent.actor.eval()
    agent.judge.eval()
    agent.meta_judge.eval()
    
    # Feature list for attribution labeling
    feature_names = [
        'Returns', 'Volume Change', 'High/Low Ratio', 'Close/Open Ratio',
        'SMA 5 Ratio', 'SMA 10 Ratio', 'SMA 20 Ratio',
        'Volume', 'High', 'Low', 'Open', 'Close'
    ]
    
    step = 0
    while not done:
        # Prepare state tensor
        if len(state.shape) == 1:
            state_reshaped = state.reshape(lookback, input_dim)
        else:
            state_reshaped = state
            
        state_tensor = torch.FloatTensor(state_reshaped).unsqueeze(0).to(device)
        states_history.append(state_reshaped)
        
        # 1. Action & Attention extraction
        with torch.no_grad():
            action, log_prob, value = agent.select_action(state, training=False)
            _, _, actor_attn = agent.actor(state_tensor)
            
            # Save the last layer's self-attention weight matrix (shape: seq_len, seq_len)
            if len(actor_attn) > 0:
                attention_maps.append(actor_attn[-1].squeeze(0).cpu().numpy())
            else:
                attention_maps.append(np.zeros((lookback, lookback)))
                
            # 2. Judge Decomposition extraction
            _, judge_components, _ = agent.judge(state_tensor)
            judge_decompositions.append(judge_components.squeeze().cpu().numpy())
            
            # 3. Meta-judge Adjustment extraction
            adjustment, _ = agent.meta_judge(state_tensor)
            meta_judge_adjustments.append(adjustment.squeeze().item())
            
        # 4. Decision Attribution (Saliency Map via autograd)
        # We perform a small backpropagation to get input gradients
        saliency = agent.get_decision_attribution(state_reshaped, action)
        decision_attributions.append(saliency)
        
        # Step environment
        state, reward, done, info = test_env.step(action)
        
        actions_taken.append(action)
        rewards_received.append(reward)
        step += 1
    
    # Calculate metrics
    portfolio_return = test_env.get_portfolio_return()
    sharpe_ratio = calculate_sharpe_ratio(np.array(rewards_received))
    max_drawdown = calculate_max_drawdown(np.array(test_env.portfolio_history))
    
    # Action distribution
    action_dist = {
        0: actions_taken.count(0) / len(actions_taken),
        1: actions_taken.count(1) / len(actions_taken),
        2: actions_taken.count(2) / len(actions_taken)
    }
    
    return {
        'portfolio_return': portfolio_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'final_portfolio_value': test_env.portfolio_value,
        'action_distribution': action_dist,
        'portfolio_history': test_env.portfolio_history,
        'actions': actions_taken,
        'rewards': rewards_received,
        # Explainability Data
        'attention_maps': attention_maps,
        'decision_attributions': decision_attributions,
        'judge_decompositions': np.array(judge_decompositions), # (n_steps, 3)
        'meta_judge_adjustments': meta_judge_adjustments,
        'states_history': states_history,
        'feature_names': feature_names
    }


def compare_with_baselines(test_features: np.ndarray, test_returns: np.ndarray):
    """
    Compare with simple baselines
    """
    baselines = {}
    
    # Buy and Hold
    buy_hold_env = CryptoTradingEnv(test_features, test_returns, initial_balance=10000.0)
    state = buy_hold_env.reset()
    done = False
    while not done:
        state, _, done, _ = buy_hold_env.step(1)  # Always buy
    baselines['Buy and Hold'] = {
        'return': buy_hold_env.get_portfolio_return(),
        'portfolio_history': buy_hold_env.portfolio_history
    }
    
    # Random
    np.random.seed(42)
    random_env = CryptoTradingEnv(test_features, test_returns, initial_balance=10000.0)
    state = random_env.reset()
    done = False
    while not done:
        action = np.random.randint(0, 3)
        state, _, done, _ = random_env.step(action)
    baselines['Random'] = {
        'return': random_env.get_portfolio_return(),
        'portfolio_history': random_env.portfolio_history
    }
    
    return baselines


def main():
    """Main evaluation function"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    df = download_crypto_data(symbol="BTC-USD", period="2y")
    
    lookback = 30
    features, returns = preprocess_data(df, lookback=lookback)
    
    # Split data
    _, _, _, _, test_features, test_returns = split_data(
        features, returns, train_ratio=0.7, val_ratio=0.15
    )
    
    input_dim = features.shape[-1]
    
    # Find latest model
    model_paths = glob.glob('results/training_*/best_model.pth')
    if not model_paths:
        print("No trained model found. Please run train.py first.")
        return
    
    latest_model = max(model_paths, key=os.path.getctime)
    print(f"Evaluating model: {latest_model}")
    results_dir = os.path.dirname(latest_model)
    
    # Evaluate model
    results = evaluate_model(
        latest_model, test_features, test_returns,
        input_dim, lookback, device
    )
    
    # Compare with baselines
    baselines = compare_with_baselines(test_features, test_returns)
    
    # Print results
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"Meta-RL-Crypto:")
    print(f"  Portfolio Return: {results['portfolio_return']:.4f}")
    print(f"  Sharpe Ratio: {results['sharpe_ratio']:.4f}")
    print(f"  Max Drawdown: {results['max_drawdown']:.4f}")
    print(f"  Final Value: ${results['final_portfolio_value']:.2f}")
    print(f"\nAction Distribution:")
    print(f"  Hold: {results['action_distribution'][0]:.2%}")
    print(f"  Buy: {results['action_distribution'][1]:.2%}")
    print(f"  Sell: {results['action_distribution'][2]:.2%}")
    
    print(f"\nBaselines:")
    for name, metrics in baselines.items():
        print(f"  {name}: {metrics['return']:.4f}")
    
    # Save text results to json
    eval_results = {
        'meta_rl_crypto': {
            'portfolio_return': float(results['portfolio_return']),
            'sharpe_ratio': float(results['sharpe_ratio']),
            'max_drawdown': float(results['max_drawdown']),
            'final_value': float(results['final_portfolio_value']),
            'action_distribution': {str(k): float(v) for k, v in results['action_distribution'].items()}
        },
        'baselines': {k: {'return': float(v['return'])} for k, v in baselines.items()}
    }
    with open(os.path.join(results_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(eval_results, f, indent=2)
        
    print(f"\nGenerating explainability visualizations...")
    
    # Plot 1: Standard comparison (Portfolio value comparison + Action distribution)
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    axes[0].plot(results['portfolio_history'], label='Meta-RL-Crypto (Ours)', linewidth=2.5, color='#1f77b4')
    for name, metrics in baselines.items():
        axes[0].plot(metrics['portfolio_history'], label=name, alpha=0.7, linestyle='--')
    axes[0].set_xlabel('Time Step')
    axes[0].set_ylabel('Portfolio Value ($)')
    axes[0].set_title('Portfolio Value Comparison')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    actions = ['Hold', 'Buy', 'Sell']
    values = [results['action_distribution'][i] for i in range(3)]
    axes[1].bar(actions, values, color=['#7f7f7f', '#2ca02c', '#d62728'], alpha=0.85, width=0.5)
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Action Distribution')
    axes[1].grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'evaluation_results.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Find interesting decisions (e.g. first buy and first sell action)
    buy_indices = [i for i, a in enumerate(results['actions']) if a == 1]
    sell_indices = [i for i, a in enumerate(results['actions']) if a == 2]
    
    # If no buy or sell, default to middle step
    rep_buy_idx = buy_indices[0] if len(buy_indices) > 0 else len(results['actions']) // 3
    rep_sell_idx = sell_indices[0] if len(sell_indices) > 0 else len(results['actions']) // 2
    
    # Plot 2: Attention Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.heatmap(results['attention_maps'][rep_buy_idx], cmap='viridis', ax=axes[0], cbar_kws={'label': 'Attention Weight'})
    axes[0].set_title(f'Self-Attention Map for Buy Decision (Step {rep_buy_idx})')
    axes[0].set_xlabel('Key Timestep (Lookback Window)')
    axes[0].set_ylabel('Query Timestep (Lookback Window)')
    
    sns.heatmap(results['attention_maps'][rep_sell_idx], cmap='viridis', ax=axes[1], cbar_kws={'label': 'Attention Weight'})
    axes[1].set_title(f'Self-Attention Map for Sell Decision (Step {rep_sell_idx})')
    axes[1].set_xlabel('Key Timestep (Lookback Window)')
    axes[1].set_ylabel('Query Timestep (Lookback Window)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'explainability_attention.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 3: Feature Saliency (Decision Attribution)
    # Average attribution across all evaluation steps
    avg_attribution = np.mean(np.array(results['decision_attributions']), axis=0) # (lookback, input_dim)
    # Sum over the lookback window to get global feature importance
    global_importance = np.sum(avg_attribution, axis=0)
    global_importance = global_importance / np.sum(global_importance)
    
    plt.figure(figsize=(10, 6))
    y_pos = np.arange(len(results['feature_names']))
    plt.barh(y_pos, global_importance, color='teal', alpha=0.8)
    plt.yticks(y_pos, results['feature_names'])
    plt.xlabel('Normalized Saliency Attribution')
    plt.title('Global Feature Importance (Decision Attribution)')
    plt.gca().invert_yaxis()  # top-down feature list
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'explainability_attribution.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 4: Judge Score Decomposition
    # shape: (n_steps, 3) -> 3 lines: Return, Risk, Regime Alignment
    n_steps = len(results['actions'])
    steps_range = np.arange(n_steps)
    
    # Smooth component curves for visibility
    window_size = min(30, n_steps // 5)
    return_score = results['judge_decompositions'][:, 0]
    risk_score = results['judge_decompositions'][:, 1]
    regime_score = results['judge_decompositions'][:, 2]
    
    def smooth(y, box_pts):
        box = np.ones(box_pts)/box_pts
        y_smooth = np.convolve(y, box, mode='same')
        return y_smooth
        
    return_score_smooth = smooth(return_score, window_size)
    risk_score_smooth = smooth(risk_score, window_size)
    regime_score_smooth = smooth(regime_score, window_size)
    
    plt.figure(figsize=(12, 6))
    plt.plot(steps_range, return_score_smooth, label='Expected Return Component', color='blue', linewidth=2)
    plt.plot(steps_range, risk_score_smooth, label='Risk Assessment Component', color='orange', linewidth=2)
    plt.plot(steps_range, regime_score_smooth, label='Regime Alignment Component', color='green', linewidth=2)
    plt.xlabel('Evaluation Time Step')
    plt.ylabel('Component Score (0 to 1)')
    plt.title('Judge Score Decomposition over Test Set')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'explainability_judge_decomposition.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 5: Meta-judge Adaptation Tracking
    plt.figure(figsize=(12, 5))
    adjustments_smooth = smooth(np.array(results['meta_judge_adjustments']), window_size)
    plt.plot(steps_range, adjustments_smooth, label='Meta-judge Adjustment Factor ($\Delta J$)', color='purple', linewidth=2)
    plt.axhline(y=0.0, color='r', linestyle='--', alpha=0.5, label='No Adjustment Baseline')
    plt.xlabel('Evaluation Time Step')
    plt.ylabel('Adjustment Factor ($\Delta J \in [-1, 1]$)')
    plt.title('Meta-judge Feedback Adjustments over Test Set')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'explainability_meta_judge.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nAll plots and visualizations successfully generated and saved to: {results_dir}/")


if __name__ == "__main__":
    main()
