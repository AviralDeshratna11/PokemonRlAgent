#!/usr/bin/env python3
"""
Train MARL Agents
Full training pipeline for the multi-agent system
"""

import argparse
import yaml
from pathlib import Path
import os
from marl_extension import MARLTrainer

def load_config(config_path):
    sess_path = Path(f'session_{os.getpid()}')
    """Load training configuration"""
    if Path(config_path).exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    # Default configuration
    return {
        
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

def main():
    parser = argparse.ArgumentParser(description='Train MARL Pokemon Red')
    parser.add_argument('--steps', type=int, default=100000,
                       help='Total training steps')
    parser.add_argument('--config', type=str, default='marl_config.yaml',
                       help='Training configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Resume from checkpoint')
    parser.add_argument('--save-freq', type=int, default=10000,
                       help='Save checkpoint frequency')
    parser.add_argument('--train-freq', type=int, default=100,
                       help='Agent training frequency')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Create trainer
    print("Initializing MARL Trainer...")
    trainer = MARLTrainer(config)
    
    # Load checkpoint if resuming
    if args.checkpoint:
        print(f"Loading checkpoint from {args.checkpoint}")
        trainer.load_checkpoint(args.checkpoint)
    
    # Start training
    print(f"\nStarting training for {args.steps} steps...")
    trainer.train(
        total_steps=args.steps,
        save_freq=args.save_freq,
        train_freq=args.train_freq
    )
    
    print("\nTraining complete!")
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
