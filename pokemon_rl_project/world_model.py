"""
Hierarchical World Model Architecture (HMBRL)
Implementation of the three-component world model with hierarchy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, List, Optional
import numpy as np

class Encoder(nn.Module):
    """
    Component V: Encoder - Compresses observation to latent state
    """
    def __init__(self, obs_dim: int, latent_dim: int = 64):
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        
        # Encoder network (MLP-based for 1D observations)
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        # Decoder network (for reconstruction loss)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, obs_dim),
            nn.Sigmoid()
        )
        
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation to latent state"""
        return self.encoder(obs)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent state back to observation"""
        return self.decoder(z)
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returns latent and reconstruction"""
        z = self.encode(obs)
        obs_hat = self.decode(z)
        return z, obs_hat


class DynamicsModel(nn.Module):
    """
    Component M: Dynamics Model - Internal simulator (RSSM)
    Learns environment dynamics in latent space
    """
    def __init__(self, latent_dim: int = 64, action_dim: int = 11, hidden_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # Recurrent State-Space Model (RSSM)
        self.rnn = nn.GRUCell(
            input_size=latent_dim + action_dim,
            hidden_size=hidden_dim
        )
        
        # Prediction heads
        self.next_state_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        self.reward_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        self.done_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, z: torch.Tensor, action: torch.Tensor, h: Optional[torch.Tensor] = None):
        """
        Predict next latent state, reward, and done flag
        
        Args:
            z: Current latent state [batch, latent_dim]
            action: Action (one-hot) [batch, action_dim]
            h: Hidden state [batch, hidden_dim]
            
        Returns:
            z_next: Next latent state
            reward: Predicted reward
            done: Predicted termination probability
            h_next: Next hidden state
        """
        batch_size = z.shape[0]
        
        if h is None:
            h = torch.zeros(batch_size, self.hidden_dim).to(z.device)
            
        # Concatenate state and action
        rnn_input = torch.cat([z, action], dim=-1)
        
        # Update hidden state
        h_next = self.rnn(rnn_input, h)
        
        # Make predictions
        z_next = self.next_state_head(h_next)
        reward = self.reward_head(h_next)
        done = self.done_head(h_next)
        
        return z_next, reward, done, h_next
    
    def imagine_trajectory(self, z: torch.Tensor, policy, horizon: int = 15):
        """
        Imagine a trajectory using the learned dynamics
        
        Args:
            z: Initial latent state
            policy: Policy to generate actions
            horizon: Imagination horizon
            
        Returns:
            Dictionary containing imagined trajectory
        """
        batch_size = z.shape[0]
        device = z.device
        
        # Storage for trajectory
        states = [z]
        actions = []
        rewards = []
        dones = []
        
        h = None
        z_current = z
        
        for t in range(horizon):
            # Get action from policy
            action_probs = policy(z_current)
            action = torch.multinomial(action_probs, 1)
            action_onehot = F.one_hot(action.squeeze(), self.action_dim).float()
            
            # Predict next state
            z_next, reward, done, h = self.forward(z_current, action_onehot, h)
            
            # Store trajectory
            states.append(z_next)
            actions.append(action)
            rewards.append(reward)
            dones.append(done)
            
            z_current = z_next
            
        return {
            'states': torch.stack(states),
            'actions': torch.stack(actions),
            'rewards': torch.stack(rewards).squeeze(-1),
            'dones': torch.stack(dones).squeeze(-1)
        }


class Controller(nn.Module):
    """
    Component C: Controller - Actor-Critic policy in latent space
    """
    def __init__(self, latent_dim: int = 64, action_dim: int = 11, 
                 subgoal_dim: int = 16, is_high_level: bool = False):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim if not is_high_level else subgoal_dim
        self.is_high_level = is_high_level
        
        input_dim = latent_dim if is_high_level else latent_dim + subgoal_dim
        
        # Shared body
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(128, self.action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic head (value function)
        self.critic = nn.Linear(128, 1)
        
    def forward(self, z: torch.Tensor, subgoal: Optional[torch.Tensor] = None):
        """
        Forward pass through controller
        
        Args:
            z: Latent state
            subgoal: Subgoal embedding (for low-level controller)
            
        Returns:
            action_probs: Action probability distribution
            value: State value estimate
        """
        if not self.is_high_level and subgoal is not None:
            x = torch.cat([z, subgoal], dim=-1)
        else:
            x = z
            
        features = self.shared(x)
        action_probs = self.actor(features)
        value = self.critic(features)
        
        return action_probs, value
    
    def get_action(self, z: torch.Tensor, subgoal: Optional[torch.Tensor] = None):
        """Sample action from policy"""
        action_probs, value = self.forward(z, subgoal)
        action = torch.multinomial(action_probs, 1)
        return action, action_probs, value


class HierarchicalWorldModel(nn.Module):
    """
    Complete Hierarchical Model-Based RL Architecture
    Combines all components with two-level hierarchy
    """
    def __init__(self, obs_dim: int, latent_dim: int = 64, 
                 action_dim: int = 11, subgoal_dim: int = 16):
        super().__init__()
        
        # Low-Level Components
        self.encoder_ll = Encoder(obs_dim, latent_dim)
        self.dynamics_ll = DynamicsModel(latent_dim, action_dim)
        self.controller_ll = Controller(latent_dim, action_dim, subgoal_dim, is_high_level=False)
        
        # High-Level Components  
        self.encoder_hl = Encoder(obs_dim, latent_dim)  # Can share with LL
        self.dynamics_hl = AbstractDynamicsModel(latent_dim, subgoal_dim)
        self.controller_hl = Controller(latent_dim, action_dim, subgoal_dim, is_high_level=True)
        
    def encode_observation(self, obs: torch.Tensor, level: str = 'low'):
        """Encode observation to latent state"""
        if level == 'low':
            z, obs_hat = self.encoder_ll(obs)
        else:
            z, obs_hat = self.encoder_hl(obs)
        return z, obs_hat
    
    def get_hierarchical_action(self, obs: torch.Tensor):
        """
        Get action using hierarchical policy
        
        1. High-level controller selects subgoal
        2. Low-level controller executes primitive action
        """
        # Encode observation
        z_ll, _ = self.encoder_ll(obs)
        z_hl, _ = self.encoder_hl(obs)
        
        # High-level decision: select subgoal
        subgoal_probs, hl_value = self.controller_hl(z_hl)
        subgoal_idx = torch.multinomial(subgoal_probs, 1)
        subgoal = F.one_hot(subgoal_idx.squeeze(), self.controller_hl.action_dim).float()
        
        # Low-level decision: select primitive action
        action, ll_probs, ll_value = self.controller_ll.get_action(z_ll, subgoal)
        
        return {
            'action': action,
            'subgoal': subgoal_idx,
            'hl_value': hl_value,
            'll_value': ll_value,
            'll_probs': ll_probs,
            'subgoal_probs': subgoal_probs
        }


class AbstractDynamicsModel(nn.Module):
    """
    High-level abstract dynamics model
    Predicts outcome of entire subgoals rather than single timesteps
    """
    def __init__(self, latent_dim: int = 64, subgoal_dim: int = 16, hidden_dim: int = 256):
        super().__init__()
        
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + subgoal_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
        
        self.reward_predictor = nn.Sequential(
            nn.Linear(latent_dim + subgoal_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
    def forward(self, z: torch.Tensor, subgoal: torch.Tensor):
        """
        Predict final state after executing subgoal
        
        Args:
            z: Initial latent state
            subgoal: Subgoal embedding
            
        Returns:
            z_final: Predicted state after subgoal completion
            reward: Cumulative reward for subgoal
        """
        x = torch.cat([z, subgoal], dim=-1)
        z_final = self.predictor(x)
        reward = self.reward_predictor(x)
        return z_final, reward
