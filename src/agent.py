"""
Meta-RL-Crypto Agent with closed-loop Actor-Judge-Meta-judge system and explainability
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict

from src.networks import ActorNetwork, JudgeNetwork, MetaJudgeNetwork
from src.environment import CryptoTradingEnv
from src.meta_learning import MAML


class MetaRLCryptoAgent:
    """
    Meta-RL-Crypto Agent implementing the closed-loop system
    """
    
    def __init__(self, input_dim: int, lookback: int, device: str = 'cpu',
                 lr: float = 3e-4, gamma: float = 0.99, eps_clip: float = 0.2,
                 meta_lr: float = 0.01):
        """
        Args:
            input_dim: Dimension of input features
            lookback: Number of timesteps to look back
            device: Device to run on
            lr: Learning rate for PPO
            gamma: Discount factor
            eps_clip: PPO clipping parameter
            meta_lr: Meta-learning rate
        """
        self.device = device
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.lookback = lookback
        self.input_dim = input_dim
        
        # Role tracking for dynamic alternation
        self.current_role = 'actor'  # 'actor', 'judge', 'meta_judge'
        self.role_performance = {'actor': [], 'judge': [], 'meta_judge': []}
        
        # Initialize networks
        self.actor = ActorNetwork(input_dim=input_dim).to(device)
        self.judge = JudgeNetwork(input_dim=input_dim).to(device)
        self.meta_judge = MetaJudgeNetwork(input_dim=input_dim).to(device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.judge_optimizer = optim.Adam(self.judge.parameters(), lr=lr)
        self.meta_judge_optimizer = optim.Adam(self.meta_judge.parameters(), lr=lr)
        
        # Meta-learning for actor
        self.actor_maml = MAML(self.actor, inner_lr=meta_lr, device=device)
        
        # Meta-learning optimizer (must be after actor is created)
        self.meta_optimizer = optim.Adam(self.actor.parameters(), lr=meta_lr)
        
        # Experience buffer
        self.buffer = {
            'states': [],
            'actions': [],
            'rewards': [],
            'log_probs': [],
            'values': [],
            'dones': []
        }
    
    def select_action(self, state: np.ndarray, training: bool = True) -> Tuple[int, float, float]:
        """
        Select action using actor network
        
        Args:
            state: Current state (flattened: lookback * input_dim)
            training: Whether in training mode
        
        Returns:
            action, log_prob, value
        """
        # Reshape flattened state to (lookback, input_dim)
        if len(state.shape) == 1:
            state = state.reshape(self.lookback, self.input_dim)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits, value, _ = self.actor(state_tensor)
            probs = F.softmax(logits, dim=-1)
            
            if training:
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
            else:
                action = torch.argmax(probs, dim=-1)
                log_prob = torch.log(probs[0, action])
        
        return action.item(), log_prob.item(), value.item()
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         log_prob: float, value: float, done: bool):
        """Store transition in buffer"""
        # Reshape state if needed
        if len(state.shape) == 1:
            state = state.reshape(self.lookback, self.input_dim)
        self.buffer['states'].append(state)
        self.buffer['actions'].append(action)
        self.buffer['rewards'].append(reward)
        self.buffer['log_probs'].append(log_prob)
        self.buffer['values'].append(value)
        self.buffer['dones'].append(done)
    
    def compute_returns(self, rewards: List[float], values: List[float], 
                       dones: List[bool]) -> Tuple[List[float], List[float]]:
        """
        Compute returns and advantages
        
        Returns:
            returns, advantages
        """
        returns = []
        advantages = []
        G = 0
        
        # Compute returns (backwards)
        for i in reversed(range(len(rewards))):
            if dones[i]:
                G = 0
            G = rewards[i] + self.gamma * G
            returns.insert(0, G)
        
        # Compute advantages
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        values_tensor = torch.FloatTensor(values).to(self.device)
        advantages_tensor = returns_tensor - values_tensor
        
        # Normalize advantages
        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)
        
        return returns, advantages_tensor.cpu().numpy().tolist()
    
    def update_actor(self, states: List[np.ndarray], actions: List[int],
                    old_log_probs: List[float], returns: List[float],
                    advantages: List[float], judge_scores: List[float] = None):
        """
        Update actor network using PPO with Judge feedback
        
        Args:
            judge_scores: Judge evaluation scores to modify advantages (optional)
        """
        # Ensure states are properly shaped
        states_array = np.array(states)
        if len(states_array.shape) == 2:  # (batch, flattened)
            states_array = states_array.reshape(len(states), self.lookback, self.input_dim)
        states_tensor = torch.FloatTensor(states_array).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        
        # Apply Judge feedback to advantages (key paper contribution)
        if judge_scores is not None:
            judge_scores_tensor = torch.FloatTensor(judge_scores).to(self.device)
            # Normalize judge scores to [0.5, 1.5] range to modulate advantages
            judge_normalized = 0.5 + judge_scores_tensor  # Scale from [0,1] to [0.5, 1.5]
            advantages_tensor = advantages_tensor * judge_normalized
        
        # Forward pass
        logits, values, _ = self.actor(states_tensor)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        
        new_log_probs = dist.log_prob(actions_tensor)
        entropy = dist.entropy().mean()
        
        # PPO loss
        ratio = torch.exp(new_log_probs - old_log_probs_tensor)
        surr1 = ratio * advantages_tensor
        surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages_tensor
        actor_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy
        
        # Value loss
        value_loss = F.mse_loss(values.squeeze(), returns_tensor)
        
        # Total loss
        total_loss = actor_loss + 0.5 * value_loss
        
        # Update
        self.actor_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()
        
        return actor_loss.item(), value_loss.item()
    
    def update_judge(self, states: List[np.ndarray], actions: List[int], returns: List[float], 
                      meta_judge_adjustments: List[float] = None):
        """
        Update judge network to evaluate trading performance with Meta-judge adjustments
        
        Args:
            states: State sequences
            actions: Actions taken
            returns: Actual returns (ground truth for evaluation)
            meta_judge_adjustments: Meta-judge adjustments to apply (optional)
        """
        states_array = np.array(states)
        if len(states_array.shape) == 2:  # (batch, flattened)
            states_array = states_array.reshape(len(states), self.lookback, self.input_dim)
        states_tensor = torch.FloatTensor(states_array).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # Compute multi-component targets
        # 1. Expected Return target (normalized actual return)
        returns_normalized = (returns_tensor - returns_tensor.min()) / (returns_tensor.max() - returns_tensor.min() + 1e-8)
        
        # 2. Risk target: 1.0 - normalized absolute return (higher is better risk/lower volatility)
        risk_target = 1.0 - returns_tensor.abs() / (returns_tensor.abs().max() + 1e-8)
        
        # 3. Regime Alignment target: 1.0 if action matches trend, 0.0 if not
        actions_tensor = torch.LongTensor(actions).to(self.device)
        regime_target = torch.zeros_like(returns_tensor)
        regime_target = torch.where((returns_tensor > 0) & (actions_tensor == 1), torch.tensor(1.0).to(self.device), regime_target)
        regime_target = torch.where((returns_tensor < 0) & ((actions_tensor == 2) | (actions_tensor == 0)), torch.tensor(1.0).to(self.device), regime_target)
        regime_target = torch.where((returns_tensor.abs() < 1e-5) & (actions_tensor == 0), torch.tensor(1.0).to(self.device), regime_target)
        
        targets = torch.stack([returns_normalized, risk_target, regime_target], dim=-1) # (batch_size, 3)
        
        # Judge predictions
        _, components, _ = self.judge(states_tensor)
        
        # Apply Meta-judge adjustments (key paper contribution)
        if meta_judge_adjustments is not None:
            adjustments_tensor = torch.FloatTensor(meta_judge_adjustments).to(self.device).unsqueeze(-1) # (batch_size, 1)
            # Adjust each of the components
            adjusted_components = torch.clamp(components + adjustments_tensor, 0.0, 1.0)
            judge_loss = F.mse_loss(adjusted_components, targets)
        else:
            # Standard loss without adjustments
            judge_loss = F.mse_loss(components, targets)
        
        # Update
        self.judge_optimizer.zero_grad()
        judge_loss.backward()
        self.judge_optimizer.step()
        
        return judge_loss.item()
    
    def update_meta_judge(self, states: List[np.ndarray], judge_scores: List[float],
                          actual_performance: List[float]):
        """
        Update meta-judge to adjust evaluation criteria
        
        Args:
            states: State sequences
            judge_scores: Current judge scores (scalar scores)
            actual_performance: Actual trading performance
        """
        states_array = np.array(states)
        if len(states_array.shape) == 2:  # (batch, flattened)
            states_array = states_array.reshape(len(states), self.lookback, self.input_dim)
        states_tensor = torch.FloatTensor(states_array).to(self.device)
        judge_scores_tensor = torch.FloatTensor(judge_scores).to(self.device)
        actual_performance_tensor = torch.FloatTensor(actual_performance).to(self.device)
        
        # Meta-judge adjustment
        adjustments, _ = self.meta_judge(states_tensor)
        adjustments = adjustments.squeeze()
        
        # Adjusted judge scores
        adjusted_scores = judge_scores_tensor + adjustments
        
        # Loss: adjusted scores should match actual performance
        # Normalize actual performance
        actual_normalized = (actual_performance_tensor - actual_performance_tensor.min()) / \
                           (actual_performance_tensor.max() - actual_performance_tensor.min() + 1e-8)
        
        meta_judge_loss = F.mse_loss(adjusted_scores, actual_normalized)
        
        # Update
        self.meta_judge_optimizer.zero_grad()
        meta_judge_loss.backward()
        self.meta_judge_optimizer.step()
        
        return meta_judge_loss.item()
    
    def clear_buffer(self):
        """Clear experience buffer"""
        for key in self.buffer:
            self.buffer[key] = []
    
    def create_meta_tasks(self, states: List[np.ndarray], returns: List[float], 
                          n_tasks: int = 5, task_size: int = 20) -> List[Tuple]:
        """
        Create meta-learning tasks from episode data
        
        Args:
            states: Episode states
            returns: Episode returns
            n_tasks: Number of tasks to create
            task_size: Size of each task
        
        Returns:
            List of (states, returns) tuples for each task
        """
        tasks = []
        n_samples = len(states)
        
        if n_samples < task_size:
            # If episode is too short, use entire episode as one task
            states_array = np.array(states)
            if len(states_array.shape) == 2:
                states_array = states_array.reshape(len(states), self.lookback, self.input_dim)
            tasks.append((
                torch.FloatTensor(states_array).to(self.device),
                torch.FloatTensor(returns).to(self.device)
            ))
            return tasks
        
        # Create multiple tasks by sampling different segments
        for _ in range(n_tasks):
            start_idx = np.random.randint(0, max(1, n_samples - task_size))
            end_idx = min(start_idx + task_size, n_samples)
            
            task_states = states[start_idx:end_idx]
            task_returns = returns[start_idx:end_idx]
            
            states_array = np.array(task_states)
            if len(states_array.shape) == 2:
                states_array = states_array.reshape(len(task_states), self.lookback, self.input_dim)
            
            tasks.append((
                torch.FloatTensor(states_array).to(self.device),
                torch.FloatTensor(task_returns).to(self.device)
            ))
        
        return tasks
    
    def determine_role(self, portfolio_return: float, judge_loss: float, 
                       meta_judge_loss: float) -> str:
        """
        Determine which role to emphasize based on performance (dynamic alternation)
        
        Args:
            portfolio_return: Current portfolio return
            judge_loss: Current judge loss
            meta_judge_loss: Current meta-judge loss
        
        Returns:
            Role to emphasize: 'actor', 'judge', or 'meta_judge'
        """
        # Track performance
        self.role_performance['actor'].append(portfolio_return)
        self.role_performance['judge'].append(judge_loss)
        self.role_performance['meta_judge'].append(meta_judge_loss)
        
        # Keep only recent performance (last 10 episodes)
        for role in self.role_performance:
            if len(self.role_performance[role]) > 10:
                self.role_performance[role] = self.role_performance[role][-10:]
        
        # Determine role based on relative performance
        if len(self.role_performance['actor']) < 3:
            return 'actor'  # Start with actor
        
        # Average recent performance
        avg_actor_perf = np.mean(self.role_performance['actor'][-5:])
        avg_judge_perf = np.mean(self.role_performance['judge'][-5:])
        avg_meta_perf = np.mean(self.role_performance['meta_judge'][-5:])
        
        # Normalize judge and meta-judge (lower is better for loss)
        normalized_judge = 1.0 / (avg_judge_perf + 1e-8)
        normalized_meta = 1.0 / (avg_meta_perf + 1e-8)
        
        # Choose role with worst relative performance
        if avg_actor_perf < 0 and normalized_judge < 0.5:
            return 'judge'
        elif normalized_judge < normalized_meta:
            return 'meta_judge'
        else:
            return 'actor'
            
    def get_decision_attribution(self, state: np.ndarray, action: int) -> np.ndarray:
        """
        Compute input saliency gradients as decision attribution scores
        
        Args:
            state: Input state (lookback, input_dim)
            action: Selected action index
            
        Returns:
            saliency: (lookback, input_dim) feature attribution weights
        """
        self.actor.eval()
        if len(state.shape) == 1:
            state = state.reshape(self.lookback, self.input_dim)
            
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        state_tensor.requires_grad = True
        
        logits, _, _ = self.actor(state_tensor)
        action_logit = logits[0, action]
        
        self.actor.zero_grad()
        action_logit.backward()
        
        saliency = state_tensor.grad.squeeze(0).abs().cpu().numpy()
        
        # Normalize saliency so it sums to 1.0
        saliency_sum = saliency.sum()
        if saliency_sum > 0:
            saliency = saliency / saliency_sum
            
        return saliency
    
    def train_step(self, env: CryptoTradingEnv, meta_tasks: List = None):
        """
        One training step: Actor -> Judge -> Meta-judge cycle with feedback loops
        
        Args:
            env: Trading environment
            meta_tasks: List of tasks for meta-learning (optional, will create if None)
        """
        # Phase 1: Actor collects experience
        state = env.reset()
        done = False
        episode_returns = []
        
        while not done:
            action, log_prob, value = self.select_action(state, training=True)
            next_state, reward, done, info = env.step(action)
            
            self.store_transition(state, action, reward, log_prob, value, done)
            state = next_state
            episode_returns.append(reward)
        
        # Compute returns and advantages
        returns, advantages = self.compute_returns(
            self.buffer['rewards'],
            self.buffer['values'],
            self.buffer['dones']
        )
        
        # Phase 2: Judge evaluates (before Actor update to provide feedback)
        states_tensor = torch.FloatTensor(np.array(self.buffer['states'])).to(self.device)
        if len(states_tensor.shape) == 2:
            states_array = np.array(self.buffer['states'])
            states_array = states_array.reshape(len(self.buffer['states']), self.lookback, self.input_dim)
            states_tensor = torch.FloatTensor(states_array).to(self.device)
        
        with torch.no_grad():
            judge_scores, _, _ = self.judge(states_tensor)
            judge_scores = judge_scores.squeeze().cpu().numpy().tolist()
        
        # Phase 3: Meta-judge provides adjustments
        with torch.no_grad():
            meta_judge_adjustments, _ = self.meta_judge(states_tensor)
            meta_judge_adjustments = meta_judge_adjustments.squeeze().cpu().numpy().tolist()
        
        # Update Judge with Meta-judge adjustments (closed-loop)
        judge_loss = self.update_judge(
            self.buffer['states'],
            self.buffer['actions'],
            returns,
            meta_judge_adjustments
        )
        
        # Update Meta-judge based on actual performance
        portfolio_return = env.get_portfolio_return()
        meta_judge_loss = self.update_meta_judge(
            self.buffer['states'],
            judge_scores,
            returns
        )
        
        # Phase 4: Update Actor with Judge feedback (key paper contribution)
        actor_loss, value_loss = self.update_actor(
            self.buffer['states'],
            self.buffer['actions'],
            self.buffer['log_probs'],
            returns,
            advantages,
            judge_scores  # Judge feedback modifies advantages
        )
        
        # Phase 5: Meta-learning update (MAML)
        if meta_tasks is None or len(meta_tasks) == 0:
            # Create tasks from current episode
            meta_tasks = self.create_meta_tasks(self.buffer['states'], returns, n_tasks=5)
        
        if len(meta_tasks) > 0:
            # Define loss function for MAML
            def maml_loss_fn(logits, targets):
                # For actor network, use cross-entropy with action targets
                # Convert returns to action preferences (simplified)
                if len(targets.shape) == 1:
                    action_targets = (targets > 0).long()
                    if len(action_targets) < logits.shape[0]:
                        action_targets = torch.zeros(logits.shape[0], dtype=torch.long).to(self.device)
                    return F.cross_entropy(logits, action_targets)
                return F.mse_loss(logits, targets)
            
            # Meta-update using MAML
            try:
                meta_loss = self.actor_maml.meta_update(
                    meta_tasks,
                    maml_loss_fn,
                    self.meta_optimizer
                )
            except Exception as e:
                # Fallback if MAML fails
                meta_loss = 0.0
        
        # Dynamic role alternation
        self.current_role = self.determine_role(portfolio_return, judge_loss, meta_judge_loss)
        
        # Clear buffer
        self.clear_buffer()
        
        return {
            'portfolio_return': portfolio_return,
            'actor_loss': actor_loss,
            'value_loss': value_loss,
            'judge_loss': judge_loss,
            'meta_judge_loss': meta_judge_loss,
            'episode_length': len(episode_returns),
            'current_role': self.current_role
        }
