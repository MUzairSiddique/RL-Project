"""
Crypto Trading Environment
"""
import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces
from typing import Tuple, Optional


class CryptoTradingEnv(gym.Env):
    """
    Cryptocurrency trading environment for RL
    
    State: Market features (OHLCV + technical indicators)
    Action: 0=Hold, 1=Buy, 2=Sell
    Reward: Portfolio return
    """
    
    def __init__(self, features: np.ndarray, returns: np.ndarray, 
                 initial_balance: float = 10000.0, transaction_cost: float = 0.001):
        """
        Args:
            features: (n_samples, lookback, n_features) market features
            returns: (n_samples,) next-period returns
            initial_balance: Starting capital
            transaction_cost: Transaction cost as fraction (e.g., 0.001 = 0.1%)
        """
        super(CryptoTradingEnv, self).__init__()
        
        self.features = features
        self.returns = returns
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        
        self.n_features = features.shape[-1]
        self.lookback = features.shape[1]
        
        # Action space: 0=Hold, 1=Buy, 2=Sell
        self.action_space = spaces.Discrete(3)
        
        # State space: flattened features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.lookback * self.n_features,),
            dtype=np.float32
        )
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        """Reset environment to initial state"""
        self.current_step = 0
        self.balance = self.initial_balance
        self.position = 0  # 0=no position, 1=long position
        self.entry_price = 0.0
        self.portfolio_value = self.initial_balance
        self.portfolio_history = [self.initial_balance]
        
        return self._get_observation()
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation"""
        obs = self.features[self.current_step].flatten()
        return obs.astype(np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Execute one step in the environment
        
        Args:
            action: 0=Hold, 1=Buy, 2=Sell
        
        Returns:
            observation, reward, done, info
        """
        if self.current_step >= len(self.features) - 1:
            return self._get_observation(), 0.0, True, {}
        
        current_return = self.returns[self.current_step]
        reward = 0.0
        
        # Execute action
        if action == 1:  # Buy
            if self.position == 0:  # Open long position
                self.position = 1
                self.entry_price = 1.0  # Normalized price
                self.balance *= (1 - self.transaction_cost)
                # Small reward for taking action (encourages exploration)
                reward = 0.001
        elif action == 2:  # Sell
            if self.position == 1:  # Close long position
                # Calculate profit/loss
                pnl = current_return - self.transaction_cost
                self.balance *= (1 + pnl)
                reward = pnl
                self.position = 0
            else:
                # Penalty for selling without position
                reward = -0.001
        else:  # Hold
            if self.position == 1:
                # Update portfolio value with current return
                reward = current_return * 0.5  # Discount for holding (encourages active trading)
            else:
                # Small penalty for holding without position
                reward = -0.0001
        
        # Update portfolio value
        if self.position == 1:
            self.portfolio_value = self.balance * (1 + current_return)
        else:
            self.portfolio_value = self.balance
        
        self.portfolio_history.append(self.portfolio_value)
        
        self.current_step += 1
        done = self.current_step >= len(self.features) - 1
        
        info = {
            'portfolio_value': self.portfolio_value,
            'balance': self.balance,
            'position': self.position,
            'return': (self.portfolio_value - self.initial_balance) / self.initial_balance
        }
        
        return self._get_observation(), reward, done, info
    
    def get_portfolio_return(self) -> float:
        """Get total portfolio return"""
        return (self.portfolio_value - self.initial_balance) / self.initial_balance

