"""
MARL Training System
Coordinates training of all agents
"""
import numpy as np
from collections import defaultdict
import time
import os

class MARLTrainer:
    """Coordinated training for multi-agent system"""
    
    def __init__(self, env_config):
        from marl_extension.modified_red_gym_env import MARLRedGymEnv
        from marl_extension.navigation_agent import NavigationAgent
        from marl_extension.battle_agent import BattleAgent
        from marl_extension.inventory_agent import InventoryAgent
        from marl_extension.training_agent import TrainingAgent
        from marl_extension.meta_controller import MetaController
        
        # Initialize environment
        self.env = MARLRedGymEnv(env_config)
        
        # Initialize agents
        self.agents = {
            'navigation': NavigationAgent(),
            'battle': BattleAgent(),
            'inventory': InventoryAgent(),
            'training': TrainingAgent()
        }
        
        # Initialize meta-controller
        self.meta_controller = MetaController(self.agents)
        
        # Training statistics
        self.stats = defaultdict(list)
        self.episode = 0
        self.total_steps = 0
        
    def train(self, total_steps=1000000, save_freq=10000, train_freq=100):
        """Main training loop"""
        print(f"Starting MARL training for {total_steps} steps...")
        print(f"Agents: {list(self.agents.keys())}")
        
        obs = self.env.reset()
        episode_reward = 0
        episode_steps = 0
        
        start_time = time.time()
        
        for step in range(total_steps):
            # Get action from MARL system
            action = self.meta_controller.coordinate_action(obs)
            
            # Execute in environment
            next_obs, reward, done, info = self.env.step(action)
            
            # Update agent experience
            self.meta_controller.update_experience(obs, action, reward, next_obs, done)
            
            # Track statistics
            episode_reward += reward
            episode_steps += 1
            self.total_steps += 1
            
            # Train agents periodically
            if step % train_freq == 0 and step > 0:
                self.meta_controller.train_agents()
            
            # Save models periodically
            if step % save_freq == 0 and step > 0:
                self.save_checkpoint(step)
            
            # Print progress
            if step % 1000 == 0:
                elapsed = time.time() - start_time
                print(f"Step {step}/{total_steps} | "
                      f"Episode {self.episode} | "
                      f"Reward: {episode_reward:.2f} | "
                      f"Agent: {self.meta_controller.current_agent.name if self.meta_controller.current_agent else 'None'} | "
                      f"Speed: {step/elapsed:.1f} steps/s")
            
            # Handle episode end
            if done:
                self.stats['episode_rewards'].append(episode_reward)
                self.stats['episode_lengths'].append(episode_steps)
                
                # Print episode summary
                print(f"Episode {self.episode} finished: "
                      f"Reward={episode_reward:.2f}, "
                      f"Steps={episode_steps}, "
                      f"Badges={next_obs.get('badges', 0)}")
                
                # Reset
                obs = self.env.reset()
                episode_reward = 0
                episode_steps = 0
                self.episode += 1
            else:
                obs = next_obs
        
        # Final save
        self.save_checkpoint(total_steps)
        print("Training complete!")
        self.print_summary()
    
    def save_checkpoint(self, step):
        """Save all models and statistics"""
        checkpoint_dir = f"checkpoints/step_{step}"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save all agents
        self.meta_controller.save_all(checkpoint_dir)
        
        # Save statistics
        import pickle
        with open(f"{checkpoint_dir}/stats.pkl", 'wb') as f:
            pickle.dump(dict(self.stats), f)
        
        print(f"Checkpoint saved at step {step}")
    
    def load_checkpoint(self, checkpoint_dir):
        """Load models and statistics"""
        # Load all agents
        self.meta_controller.load_all(checkpoint_dir)
        
        # Load statistics
        import pickle
        stats_path = f"{checkpoint_dir}/stats.pkl"
        if os.path.exists(stats_path):
            with open(stats_path, 'rb') as f:
                self.stats = defaultdict(list, pickle.load(f))
        
        print(f"Checkpoint loaded from {checkpoint_dir}")
    
    def print_summary(self):
        """Print training summary"""
        if self.stats['episode_rewards']:
            print("\n=== Training Summary ===")
            print(f"Total episodes: {self.episode}")
            print(f"Total steps: {self.total_steps}")
            print(f"Average reward: {np.mean(self.stats['episode_rewards']):.2f}")
            print(f"Max reward: {max(self.stats['episode_rewards']):.2f}")
            print(f"Average episode length: {np.mean(self.stats['episode_lengths']):.1f}")
            
            # Agent performance
            perf = self.meta_controller.agent_performance
            print("\nAgent Performance:")
            for agent, score in perf.items():
                print(f"  {agent}: {score:.2f}")
