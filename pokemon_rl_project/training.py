"""
Three-Phase Training Loop for Hierarchical World Model
Implements the training cycle: data collection, world model training, and policy learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from collections import deque
from typing import Dict, List, Tuple
from tqdm import tqdm
import random

class ReplayBuffer:
    """Experience replay buffer for storing transitions"""
    
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)
        
    def push(self, obs, action, reward, next_obs, done):
        """Store a transition"""
        self.buffer.append((obs, action, reward, next_obs, done))
        
    def sample(self, batch_size: int):
        """Sample a batch of transitions"""
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)
        
        return (
            torch.FloatTensor(obs),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(next_obs),
            torch.FloatTensor(dones)
        )
    
    def __len__(self):
        return len(self.buffer)


class HMBRLTrainer:
    """
    Trainer for Hierarchical Model-Based RL
    Implements the three-phase training loop
    """
    
    def __init__(self, env, model, config: Dict):
        """
        Initialize trainer
        
        Args:
            env: Pokemon environment
            model: HierarchicalWorldModel
            config: Training configuration
        """
        self.env = env
        self.model = model
        self.config = config
        
        # Create replay buffer
        self.replay_buffer = ReplayBuffer(config.get('buffer_size', 100000))
        
        # Optimizers for each component
        self.optim_encoder_ll = optim.Adam(
            model.encoder_ll.parameters(), 
            lr=config.get('lr_encoder', 1e-3)
        )
        self.optim_dynamics_ll = optim.Adam(
            model.dynamics_ll.parameters(),
            lr=config.get('lr_dynamics', 1e-3)
        )
        self.optim_controller_ll = optim.Adam(
            model.controller_ll.parameters(),
            lr=config.get('lr_controller', 3e-4)
        )
        
        # High-level optimizers
        self.optim_encoder_hl = optim.Adam(
            model.encoder_hl.parameters(),
            lr=config.get('lr_encoder', 1e-3)
        )
        self.optim_dynamics_hl = optim.Adam(
            model.dynamics_hl.parameters(),
            lr=config.get('lr_dynamics', 1e-3)
        )
        self.optim_controller_hl = optim.Adam(
            model.controller_hl.parameters(),
            lr=config.get('lr_controller', 3e-4)
        )
        
        # Training statistics
        self.stats = {
            'episode_rewards': [],
            'encoder_losses': [],
            'dynamics_losses': [],
            'actor_losses': [],
            'critic_losses': []
        }
        
    def phase1_collect_data(self, num_steps: int = 1000):
        """
        Phase 1: Data Collection
        Interact with real environment to collect experience
        """
        print(f"Phase 1: Collecting {num_steps} steps of experience...")
        
        obs = self.env.reset()
        episode_reward = 0
        
        for step in tqdm(range(num_steps)):
            # Convert observation to tensor
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            
            # Get action from hierarchical policy
            with torch.no_grad():
                action_dict = self.model.get_hierarchical_action(obs_tensor)
                action = action_dict['action'].item()
            
            # Execute action in environment
            next_obs, reward, done, info = self.env.step(action)
            episode_reward += reward
            
            # Store transition
            self.replay_buffer.push(obs, action, reward, next_obs, done)
            
            # Reset if episode ends
            if done:
                self.stats['episode_rewards'].append(episode_reward)
                obs = self.env.reset()
                episode_reward = 0
            else:
                obs = next_obs
                
        print(f"Collected {len(self.replay_buffer)} total experiences")
        
    def phase2_train_world_model(self, num_updates: int = 100):
        """
        Phase 2: World Model Training
        Train encoder and dynamics model on collected data
        """
        if len(self.replay_buffer) < self.config.get('batch_size', 32):
            return
            
        print(f"Phase 2: Training world model for {num_updates} updates...")
        
        batch_size = self.config.get('batch_size', 32)
        
        for update in tqdm(range(num_updates)):
            # Sample batch from replay buffer
            obs, actions, rewards, next_obs, dones = self.replay_buffer.sample(batch_size)
            
            # === Train Low-Level Encoder ===
            z, obs_hat = self.model.encoder_ll(obs)
            z_next, next_obs_hat = self.model.encoder_ll(next_obs)
            
            # Reconstruction loss
            recon_loss = F.mse_loss(obs_hat, obs) + F.mse_loss(next_obs_hat, next_obs)
            
            self.optim_encoder_ll.zero_grad()
            recon_loss.backward()
            self.optim_encoder_ll.step()
            
            # === Train Low-Level Dynamics ===
            with torch.no_grad():
                z, _ = self.model.encoder_ll(obs)
                z_next_true, _ = self.model.encoder_ll(next_obs)
            
            # Convert actions to one-hot
            actions_onehot = F.one_hot(actions, self.model.dynamics_ll.action_dim).float()
            
            # Predict next state
            z_next_pred, reward_pred, done_pred, _ = self.model.dynamics_ll(z, actions_onehot)
            
            # Dynamics loss
            dynamics_loss = F.mse_loss(z_next_pred, z_next_true)
            dynamics_loss += F.mse_loss(reward_pred.squeeze(), rewards)
            dynamics_loss += F.binary_cross_entropy(done_pred.squeeze(), dones)
            
            self.optim_dynamics_ll.zero_grad()
            dynamics_loss.backward()
            self.optim_dynamics_ll.step()
            
            # Store losses
            self.stats['encoder_losses'].append(recon_loss.item())
            self.stats['dynamics_losses'].append(dynamics_loss.item())
            
        print(f"World model training complete")
        
    def phase3_policy_learning(self, num_updates: int = 50):
        """
        Phase 3: Policy Learning in Imagination
        Train controller using imagined trajectories
        """
        if len(self.replay_buffer) < self.config.get('batch_size', 32):
            return
            
        print(f"Phase 3: Learning policy in imagination for {num_updates} updates...")
        
        batch_size = self.config.get('batch_size', 32)
        horizon = self.config.get('imagination_horizon', 15)
        gamma = self.config.get('gamma', 0.99)
        
        for update in tqdm(range(num_updates)):
            # Sample starting states
            obs, _, _, _, _ = self.replay_buffer.sample(batch_size)
            
            # Encode to latent space
            with torch.no_grad():
                z, _ = self.model.encoder_ll(obs)
            
            # === Low-Level Policy Learning ===
            # Generate imagined trajectory
            trajectory = self.model.dynamics_ll.imagine_trajectory(
                z, 
                lambda x: self.model.controller_ll(x)[0],
                horizon
            )
            
            # Compute returns (rewards-to-go)
            returns = []
            G = 0
            for r in reversed(trajectory['rewards']):
                G = r + gamma * G
                returns.insert(0, G)
            returns = torch.tensor(returns)
            
            # Actor-Critic loss
            actor_loss = 0
            critic_loss = 0
            
            for t in range(horizon):
                state = trajectory['states'][t]
                action = trajectory['actions'][t]
                G_t = returns[t]
                
                # Get policy outputs
                action_probs, value = self.model.controller_ll(state)
                
                # Advantage
                advantage = G_t - value.squeeze()
                
                # Actor loss (policy gradient)
                log_prob = torch.log(action_probs.gather(1, action) + 1e-8)
                actor_loss -= (log_prob * advantage.detach()).mean()
                
                # Critic loss (value function)
                critic_loss += F.mse_loss(value.squeeze(), G_t)
                
            # Total loss
            total_loss = actor_loss + 0.5 * critic_loss
            
            self.optim_controller_ll.zero_grad()
            total_loss.backward()
            self.optim_controller_ll.step()
            
            # Store losses
            self.stats['actor_losses'].append(actor_loss.item())
            self.stats['critic_losses'].append(critic_loss.item())
            
        print(f"Policy learning complete")
        
    def train(self, num_cycles: int = 100):
        """
        Main training loop - cycle through all three phases
        
        Args:
            num_cycles: Number of complete training cycles
        """
        print(f"Starting HMBRL training for {num_cycles} cycles...")
        
        for cycle in range(num_cycles):
            print(f"\n=== Training Cycle {cycle + 1}/{num_cycles} ===")
            
            # Phase 1: Collect real experience
            self.phase1_collect_data(
                num_steps=self.config.get('collection_steps', 1000)
            )
            
            # Phase 2: Train world model
            self.phase2_train_world_model(
                num_updates=self.config.get('world_model_updates', 100)
            )
            
            # Phase 3: Train policy in imagination
            self.phase3_policy_learning(
                num_updates=self.config.get('policy_updates', 50)
            )
            
            # Log statistics
            if self.stats['episode_rewards']:
                avg_reward = np.mean(self.stats['episode_rewards'][-10:])
                print(f"Average reward (last 10 episodes): {avg_reward:.2f}")
            
            # Save checkpoint periodically
            if (cycle + 1) % 10 == 0:
                self.save_checkpoint(f"checkpoint_cycle_{cycle + 1}.pt")
                
    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state': self.model.state_dict(),
            'optim_encoder_ll': self.optim_encoder_ll.state_dict(),
            'optim_dynamics_ll': self.optim_dynamics_ll.state_dict(),
            'optim_controller_ll': self.optim_controller_ll.state_dict(),
            'stats': self.stats
        }
        torch.save(checkpoint, filename)
        print(f"Checkpoint saved to {filename}")
        
    def load_checkpoint(self, filename: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filename)
        self.model.load_state_dict(checkpoint['model_state'])
        self.optim_encoder_ll.load_state_dict(checkpoint['optim_encoder_ll'])
        self.optim_dynamics_ll.load_state_dict(checkpoint['optim_dynamics_ll'])
        self.optim_controller_ll.load_state_dict(checkpoint['optim_controller_ll'])
        self.stats = checkpoint['stats']
        print(f"Checkpoint loaded from {filename}")
