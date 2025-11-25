"""
Main Training Script for Pokémon RL World Model
Complete implementation bringing all components together
"""

import argparse
import yaml
import torch
import numpy as np
from pathlib import Path

from environmentnew import PokemonEnvironment
from world_model import HierarchicalWorldModel
from training import HMBRLTrainer

def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description='Train Pokémon RL World Model')
    parser.add_argument('--rom', type=str, required=True, 
                       help='Path to Pokémon ROM file')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use for training')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config) if Path(args.config).exists() else get_default_config()
    
    print("=== Pokémon RL World Model Training ===")
    print(f"ROM: {args.rom}")
    print(f"Device: {args.device}")
    print(f"Config: {config}")
    
    # Create environment
    print("\nInitializing Pokémon environment...")
    env = PokemonEnvironment(
        rom_path=args.rom,
        emulator_speed=config.get('emulator_speed', 0)
    )
    
    # Get observation dimension
    obs = env.reset()
    obs_dim = len(obs)
    print(f"Observation dimension: {obs_dim}")
    
    # Create hierarchical world model
    print("\nCreating Hierarchical World Model...")
    model = HierarchicalWorldModel(
        obs_dim=obs_dim,
        latent_dim=config.get('latent_dim', 64),
        action_dim=config.get('action_dim', 11),
        subgoal_dim=config.get('subgoal_dim', 16)
    ).to(args.device)
    
    # Create trainer
    trainer = HMBRLTrainer(env, model, config)
    
    # Load checkpoint if provided
    if args.checkpoint:
        print(f"\nLoading checkpoint from {args.checkpoint}")
        trainer.load_checkpoint(args.checkpoint)
    
    # Start training
    print("\nStarting training...")
    trainer.train(num_cycles=config.get('num_cycles', 100))
    
    # Save final model
    final_checkpoint = 'final_model.pt'
    trainer.save_checkpoint(final_checkpoint)
    print(f"\nTraining complete! Final model saved to {final_checkpoint}")
    
    # Clean up
    env.close()

def get_default_config():
    """Get default training configuration"""
    return {
        # Environment settings
        'emulator_speed': 0,  # 0 = unbounded speed
        
        # Model architecture
        'latent_dim': 64,
        'action_dim': 11,
        'subgoal_dim': 16,
        
        # Training hyperparameters
        'batch_size': 32,
        'buffer_size': 100000,
        'gamma': 0.99,
        'imagination_horizon': 15,
        
        # Learning rates
        'lr_encoder': 1e-3,
        'lr_dynamics': 1e-3,
        'lr_controller': 3e-4,
        
        # Training schedule
        'num_cycles': 100,
        'collection_steps': 1000,
        'world_model_updates': 100,
        'policy_updates': 50
    }

if __name__ == '__main__':
    main()
