"""
Base framework for all MARL agents
"""
import numpy as np
from abc import ABC, abstractmethod
from collections import deque
from stable_baselines3 import PPO as PPO2
import pickle

class BaseAgent(ABC):
    """Base class for all specialized agents"""
    
    def __init__(self, name, state_dim, action_dim, model_type='PPO2'):
        self.name = name
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model = None
        self.memory = deque(maxlen=10000)
        self.performance_metrics = {}
        self.model_type = model_type
        self.epsilon = 0.1  # Exploration rate
        self.training_steps = 0
        
    @abstractmethod
    def preprocess_state(self, raw_obs):
        """Convert raw observation to agent-specific state"""
        pass
    
    @abstractmethod
    def get_reward(self, obs, action, next_obs, base_reward):
        """Calculate agent-specific reward"""
        pass
    
    def act(self, state, deterministic=False):
        """Select action based on current state"""
        # Epsilon-greedy exploration
        if not deterministic and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        
        if self.model:
            action, _ = self.model.predict(state, deterministic=deterministic)
            return action
        return np.random.randint(0, self.action_dim)
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in memory"""
        self.memory.append({
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done
        })
    
    def train(self, batch_size=32):
        """Train the agent's model"""
        if len(self.memory) < batch_size:
            return
        
        # Sample batch from memory
        batch = np.random.choice(self.memory, batch_size, replace=False)
        
        # Prepare training data
        states = np.array([e['state'] for e in batch])
        actions = np.array([e['action'] for e in batch])
        rewards = np.array([e['reward'] for e in batch])
        next_states = np.array([e['next_state'] for e in batch])
        dones = np.array([e['done'] for e in batch])
        
        # Train model (implement based on model type)
        if self.model and hasattr(self.model, 'train_batch'):
            self.model.train_batch(states, actions, rewards, next_states, dones)
        
        self.training_steps += 1
        
        # Decay epsilon
        self.epsilon = max(0.05, self.epsilon * 0.99995)
    
    def save(self, path):
        """Save agent model and memory"""
        import os
        os.makedirs(path, exist_ok=True)
        
        # Save model
        if self.model:
            self.model.save(f"{path}/{self.name}_model")
        
        # Save memory and metrics
        with open(f"{path}/{self.name}_data.pkl", 'wb') as f:
            pickle.dump({
                'memory': list(self.memory),
                'metrics': self.performance_metrics,
                'epsilon': self.epsilon,
                'training_steps': self.training_steps
            }, f)
    
    def load(self, path):
        """Load agent model and memory"""
        import os
        
        # Load model
        model_path = f"{path}/{self.name}_model.zip"
        if os.path.exists(model_path):
            if self.model_type == 'PPO2':
                self.model = PPO2.load(model_path[:-4])  # Remove .zip extension
        
        # Load memory and metrics
        data_path = f"{path}/{self.name}_data.pkl"
        if os.path.exists(data_path):
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
                self.memory = deque(data['memory'], maxlen=10000)
                self.performance_metrics = data['metrics']
                self.epsilon = data.get('epsilon', 0.1)
                self.training_steps = data.get('training_steps', 0)
    
    def save_context(self, obs):
        """Save current context for resumption"""
        self.last_context = obs
    
    def load_context(self, obs):
        """Load relevant context for activation"""
        # Can be overridden by specific agents
        pass
