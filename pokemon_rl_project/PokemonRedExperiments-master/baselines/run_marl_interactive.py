#!/usr/bin/env python3
"""
Run MARL System Interactively
Watch the multi-agent system play Pokemon Red
"""

import sys
import time
import argparse
import os
from pathlib import Path

# Import MARL components
from marl_extension import (
    NavigationAgent, BattleAgent, InventoryAgent, 
    TrainingAgent, MetaController, MARLRedGymEnv
)

def run_interactive(rom_path, checkpoint=None, headless=False):
    """Run MARL system interactively"""
    
    print("=== MARL Pokemon Red - Interactive Mode ===\n")
    # Define sess_path before using it in the config
    sess_path = Path(f'session_{os.getpid()}')
    # Environment configuration
    env_config = {
        'debug': False,
        'session_path': sess_path,
        'save_final_state': True,
        'print_rewards': True,
        'video_frame_interval': 20,
        'gb_path': './PokemonRed.gb',
        'init_state': './has_pokedex_nballs.state',
        'action_freq': 24,
        'max_steps': 5000000,
        'window': 60,
        'extra_buttons': False,
        'head_path': None,
        'headless': False,
        'save_video': False,
        'fast_video': False,
        'early_stop': False,
        
        # --- NEW KEYS ADDED ---
        'sim_frame_dist': 2_000_000.0,  # Sensitivity for detecting "stuck" frames
        'reward_scale': 4.0
    }
    
    # Initialize environment
    print("Initializing environment...")
    env = MARLRedGymEnv(env_config)
    
    # Initialize agents
    print("Initializing agents...")
    agents = {
        'navigation': NavigationAgent(),
        'battle': BattleAgent(),
        'inventory': InventoryAgent(),
        'training': TrainingAgent()
    }
    
    # Load checkpoint if provided
    if checkpoint:
        print(f"Loading checkpoint from {checkpoint}")
        for name, agent in agents.items():
            try:
                agent.load(checkpoint)
                print(f"  ✓ Loaded {name}")
            except Exception as e:
                print(f"  ✗ Failed to load {name}: {e}")
    
    # Initialize meta-controller
    meta_controller = MetaController(agents)
    
    # Run game
    print("\nStarting game...\n")
    obs = env.reset()
    
    total_reward = 0
    step = 0
    last_badges = 0
    
    try:
        while True:
            # Get action from MARL
            action = meta_controller.coordinate_action(obs)
            
            # Execute action
            next_obs, reward, done, info = env.step(action)
            
            # Update experience
            meta_controller.update_experience(obs, action, reward, next_obs, done)
            
            total_reward += reward
            step += 1
            
            # Print status periodically
            if step % 500 == 0:
                agent_name = meta_controller.current_agent.name if meta_controller.current_agent else "None"
                print(f"Step {step:5d} | Agent: {agent_name:10s} | "
                      f"Pos: ({next_obs['x_pos']:3d}, {next_obs['y_pos']:3d}) | "
                      f"Map: {next_obs['map_id']:3d} | "
                      f"Badges: {next_obs.get('badges', 0)} | "
                      f"Reward: {total_reward:6.1f}")
            
            # Check for milestones
            badges = next_obs.get('badges', 0)
            if badges > last_badges:
                print(f"\n🏆 BADGE EARNED! Total: {badges}/8\n")
                last_badges = badges
            
            # Check for Mt. Moon completion
            if obs.get('map_id') in [59, 60, 61] and next_obs.get('map_id') == 3:
                print("\n🎉 MT. MOON COMPLETED! Entered Cerulean City!\n")
            
            # Handle episode end
            if done:
                print(f"\nEpisode complete!")
                print(f"Total steps: {step}")
                print(f"Total reward: {total_reward:.2f}")
                print(f"Final badges: {next_obs.get('badges', 0)}")
                
                response = input("\nContinue? (y/n): ")
                if response.lower() != 'y':
                    break
                    
                obs = env.reset()
                total_reward = 0
                step = 0
            else:
                obs = next_obs
            
            # Small delay for visualization
            if not headless:
                time.sleep(0.01)
                
    except KeyboardInterrupt:
        print("\n\nStopped by user")
    
    finally:
        env.close()
        print("\nEnvironment closed.")
        
        # Print final statistics
        status = meta_controller.get_status()
        print("\n=== Final Statistics ===")
        print(f"Agent Performance:")
        for agent, perf in status['performance'].items():
            print(f"  {agent}: {perf:.2f}")

def main():
    parser = argparse.ArgumentParser(description='Run MARL Pokemon Red')
    parser.add_argument('--rom', type=str, default='PokemonRed.gb',
                       help='Path to Pokemon Red ROM')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint directory')
    parser.add_argument('--headless', action='store_true',
                       help='Run without display')
    
    args = parser.parse_args()
    
    # Check ROM exists
    if not Path(args.rom).exists():
        print(f"Error: ROM file not found: {args.rom}")
        print("Please provide a valid Pokemon Red ROM file")
        return 1
    
    run_interactive(args.rom, args.checkpoint, args.headless)
    return 0

if __name__ == "__main__":
    sys.exit(main())
