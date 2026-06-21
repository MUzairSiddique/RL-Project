"""
Meta-learning components (simplified MAML)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Callable
import copy


class MAML:
    """
    Model-Agnostic Meta-Learning (MAML) for fast adaptation
    Simplified version for the crypto trading task
    """
    
    def __init__(self, model: nn.Module, inner_lr: float = 0.01, 
                 inner_steps: int = 1, device: str = 'cpu'):
        """
        Args:
            model: Model to meta-learn
            inner_lr: Learning rate for inner loop (task-specific adaptation)
            inner_steps: Number of gradient steps in inner loop
            device: Device to run on
        """
        self.model = model
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.device = device
        self.model.to(device)
    
    def adapt(self, task_data: Tuple[torch.Tensor, torch.Tensor], 
              loss_fn: Callable) -> nn.Module:
        """
        Adapt model to a specific task (inner loop)
        
        Args:
            task_data: (X, y) tuple for the task
            loss_fn: Loss function
        
        Returns:
            Adapted model
        """
        # Create a copy of the model
        adapted_model = copy.deepcopy(self.model)
        adapted_model.train()
        
        X, y = task_data
        X = X.to(self.device)
        y = y.to(self.device)
        
        # Inner loop: few gradient steps
        for _ in range(self.inner_steps):
            # Forward pass
            if isinstance(adapted_model, nn.Module):
                # For actor network
                if hasattr(adapted_model, 'policy_head'):
                    logits, _, _ = adapted_model(X)
                    loss = loss_fn(logits, y)
                else:
                    output = adapted_model(X)
                    loss = loss_fn(output, y)
            else:
                output = adapted_model(X)
                loss = loss_fn(output, y)
            
            # Compute gradients
            adapted_model.zero_grad()
            loss.backward()
            
            # Manual gradient step (meta-learning style)
            with torch.no_grad():
                for param in adapted_model.parameters():
                    if param.grad is not None:
                        param.data -= self.inner_lr * param.grad
        
        return adapted_model
    
    def meta_update(self, tasks: List[Tuple[torch.Tensor, torch.Tensor]], 
                   loss_fn: Callable, meta_optimizer: optim.Optimizer):
        """
        Meta-update (outer loop) - simplified first-order MAML
        
        Args:
            tasks: List of (X, y) tuples for different tasks
            loss_fn: Loss function
            meta_optimizer: Optimizer for meta-parameters
        
        Returns:
            Average meta-loss
        """
        if len(tasks) == 0:
            return 0.0
        
        meta_optimizer.zero_grad()
        
        # Simplified MAML: compute average loss across tasks
        # This is a first-order approximation (doesn't compute second-order gradients)
        task_losses = []
        for task_data in tasks:
            X, y = task_data
            X = X.to(self.device)
            y = y.to(self.device)
            
            # Forward pass with current model
            if hasattr(self.model, 'policy_head'):
                logits, _, _ = self.model(X)
                loss = loss_fn(logits, y)
            else:
                output = self.model(X)
                loss = loss_fn(output, y)
            
            task_losses.append(loss)
        
        # Average loss across tasks
        avg_loss = sum(task_losses) / len(task_losses)
        
        # Compute gradients and update
        avg_loss.backward()
        meta_optimizer.step()
        
        return avg_loss.item()
