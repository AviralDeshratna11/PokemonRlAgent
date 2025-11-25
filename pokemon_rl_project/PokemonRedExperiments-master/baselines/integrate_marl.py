#!/usr/bin/env python3
"""
MARL Integration Script
Sets up MARL system with PokemonRedExperiments
"""

import os
import sys

def check_base_environment():
    """Verify we're in the right directory"""
    required_files = ['red_gym_env.py', 'run_pretrained_interactive.py']
    
    for file in required_files:
        if not os.path.exists(file):
            print(f"❌ Error: {file} not found!")
            print("Please run this from PokemonRedExperiments root directory")
            return False
    return True

def check_marl_files():
    """Check if MARL files are present"""
    required_files = [
        'marl_extension/__init__.py',
        'marl_extension/marl_framework.py',
        'marl_extension/navigation_agent.py',
        'marl_extension/battle_agent.py',
        'marl_extension/meta_controller.py'
    ]
    
    missing = []
    for file in required_files:
        if not os.path.exists(file):
            missing.append(file)
    
    if missing:
        print("⚠️ Missing MARL files:")
        for file in missing:
            print(f"  - {file}")
        return False
    return True

def create_directories():
    """Create necessary directories"""
    dirs = ['checkpoints', 'logs', 'models']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"✓ Created {d}/ directory")

def main():
    print("=== MARL Integration Check ===\n")
    
    # Check base environment
    if not check_base_environment():
        return False
    print("✓ Base environment found")
    
    # Check MARL files
    if not check_marl_files():
        print("\nPlease ensure all MARL files are created first!")
        return False
    print("✓ All MARL files present")
    
    # Create directories
    create_directories()
    
    print("\n=== Integration Complete! ===")
    print("\nYou can now:")
    print("1. Train: python train_marl.py")
    print("2. Run interactive: python run_marl_interactive.py")
    print("3. Quick test: python test_marl_minimal.py")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
