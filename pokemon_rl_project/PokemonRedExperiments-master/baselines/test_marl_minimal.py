#!/usr/bin/env python3
"""
Minimal MARL Test
Quick test to verify everything connects properly
"""

import numpy as np
import os
from red_gym_env import RedGymEnv
from pathlib import Path

class SimpleNavigationAgent:
    """Minimal navigation agent for testing"""
    
    def __init__(self):
        self.visited = set()
        self.position_history = []
        
    def act(self, obs):
        # Extract position
        x = obs.get('x_pos', 0)
        y = obs.get('y_pos', 0)
        map_id = obs.get('map_id', 0)
        
        # Track position
        self.position_history.append((x, y))
        if len(self.position_history) > 50:
            self.position_history.pop(0)
        
        # Check if stuck
        if len(self.position_history) == 50:
            unique = len(set(self.position_history))
            if unique < 10:
                # Stuck - increase exploration
                return np.random.randint(0, 4)
        
        # Check if in Mt. Moon
        if map_id in [59, 60, 61]:
            # Higher exploration in maze
            if np.random.random() < 0.3:
                return np.random.randint(0, 4)
        
        # Normal exploration
        if np.random.random() < 0.1:
            return np.random.randint(0, 4)
        
        # Default: move up
        return 0

def test_minimal():
    """Run minimal test"""
    
    print("=== Minimal MARL Test ===\n")
    sess_path = Path(f'session_{os.getpid()}')
    # Check ROM exists
    rom_path = 'PokemonRed.gb'
    if not Path(rom_path).exists():
        print(f"Error: ROM not found at {rom_path}")
        print("Please provide Pokemon Red ROM")
        return False
    
    # Create environment
    config = {
        'debug': False,
        'session_path': sess_path,
        'save_final_state': True,
        'print_rewards': True,
        'video_frame_interval': 20, # Save a video frame every 20 steps
        'gb_path': './PokemonRed.gb', # <--- CHECK THIS PATH (Your ROM file)
        'init_state': './has_pokedex_nballs.state', # <--- CHECK THIS PATH (Your Save State)
        'action_freq': 24, # Actions per second equivalent
        'max_steps': 2048, # How long the episode lasts
        'window': 60, # Window size for rewards
        'extra_buttons': False,
        'head_path': None, # Path to headless wrapper if needed
        'headless': True,      # run without a pop-up window
        'save_video': False,   # prevents looking for video paths
        'fast_video': True,
        'early_stop': False,
        'sim_frame_dist': 2_000_000.0,  # Sensitivity for detecting "stuck" frames
        'reward_scale': 4.0
    }
    
    print("Creating environment...")
    env = RedGymEnv(config)
    
    print("Creating simple agent...")
    agent = SimpleNavigationAgent()
    
    print("Starting test run...\n")
    obs, _ = env.reset()
    
    
    # Add position extraction
    def get_position(env):
        return {
            'x_pos': env.read_m(0xD362),
            'y_pos': env.read_m(0xD361),
            'map_id': env.read_m(0xD35E)
        }
    
    total_reward = 0
    for step in range(5000):
        # Get position
        pos_info = get_position(env)
        # obs.update(pos_info)
        
        # Get action
        action = agent.act(pos_info)
        
        # Step environment
        obs, reward, done, _, info = env.step(action)
        pos_info = info  # Update position info for the next loop
        if 'x_pos' not in pos_info:
            pos_info['x_pos'] = 0
            pos_info['y_pos'] = 0
            pos_info['map_id'] = 0
    # -----------------------------

    # 2. Start your loop
    for step in range(config['max_steps']):
        # Now this print line will work because we added the defaults above
        print(f"Step {step}: Pos ({pos_info['x_pos']}, {pos_info['y_pos']})...")
        total_reward += reward
        
        # Print progress
        if step % 500 == 0:
            print(f"Step {step}: Pos ({pos_info['x_pos']}, {pos_info['y_pos']}), "
                  f"Map {pos_info['map_id']}, Reward {total_reward:.2f}")
        
        if done:
            print("Episode done, resetting...")
            obs = env.reset()
            
    
    env.close()
    print(f"\nTest complete! Total reward: {total_reward:.2f}")
    return True

if __name__ == "__main__":
    import sys
    success = test_minimal()
    sys.exit(0 if success else 1)
