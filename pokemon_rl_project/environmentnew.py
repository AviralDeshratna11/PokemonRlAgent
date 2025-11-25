"""
Environment Layer: Python-Emulator Bridge for Pokémon RL
This module handles interaction with the mGBA emulator
"""

import numpy as np
from typing import Dict, Tuple, Any, Optional
import struct

class PokemonEnvironment:
    """
    Wrapper for mGBA emulator to create a Gym-like environment
    """
    
    def __init__(self, rom_path: str, emulator_speed: int = 0):
        """
        Initialize the Pokémon environment
        
        Args:
            rom_path: Path to Pokémon ROM (FireRed/LeafGreen/Emerald)
            emulator_speed: Speed multiplier for emulator (0 = unbounded)
        """
        self.rom_path = rom_path
        self.emulator_speed = emulator_speed
        self.core = None
        self.initialized = False
        
        # Memory addresses for FireRed v1.0
        self.memory_map = {
            'player_x': 0x03005008,
            'player_y': 0x0300500A,
            'map_id': 0x0300500D,
            'money': 0x0300502C,
            'party_start': 0x02024284,
            'event_flags': 0x02022B4B,
            'in_battle': 0x02022B4C,
            'badges': 0x02025A58
        }
        
        # Action space (GBA buttons)
        self.actions = {
            0: 'A',
            1: 'B', 
            2: 'Start',
            3: 'Select',
            4: 'Up',
            5: 'Down',
            6: 'Left',
            7: 'Right',
            8: 'L',
            9: 'R',
            10: 'None'  # No action
        }
        
    def setup_emulator(self):
        """Initialize mGBA emulator with Python bindings"""
        try:
            import mgba.core
            import mgba.image
            
            # Create core
            self.core = mgba.core.load_path(self.rom_path)
            if not self.core:
                raise ValueError(f"Failed to load ROM: {self.rom_path}")
            
            # Setup screen buffer
            self.width, self.height = self.core.desired_video_dimensions()
            self.buffer = mgba.image.Image(self.width, self.height)
            self.core.set_video_buffer(self.buffer)
            
            # Reset and start
            self.core.reset()
            self.initialized = True
            
        except ImportError:
            print("Error: mGBA Python bindings not found!")
            print("Please build mGBA from source with -DBUILD_PYTHON=ON")
            raise
            
    def read_memory(self, address: int, size: int = 1) -> int:
        """Read value from emulator memory"""
        if not self.initialized:
            return 0
        
        value = 0
        for i in range(size):
            byte = self.core.read_8(address + i, 'cpu')
            value |= byte << (8 * i)
        return value
    
    def get_observation(self) -> np.ndarray:
        """
        Get current game state as a 1D Ground Truth vector
        Returns: Flattened numpy array of game state
        """
        obs = []
        
        # Player position and map
        obs.append(self.read_memory(self.memory_map['player_x'], 2))
        obs.append(self.read_memory(self.memory_map['player_y'], 2))
        obs.append(self.read_memory(self.memory_map['map_id'], 1))
        
        # Money (XOR encrypted in FireRed)
        money = self.read_memory(self.memory_map['money'], 4)
        money ^= 0x00000000  # Decrypt if needed
        obs.append(money)
        
        # Party Pokémon data (simplified - first Pokémon only)
        party_addr = self.memory_map['party_start']
        obs.append(self.read_memory(party_addr, 2))  # Species
        obs.append(self.read_memory(party_addr + 0x24, 2))  # Current HP
        obs.append(self.read_memory(party_addr + 0x26, 2))  # Max HP
        obs.append(self.read_memory(party_addr + 0x28, 1))  # Level
        
        # Game progress flags (first 64 flags)
        for i in range(8):
            flags_byte = self.read_memory(self.memory_map['event_flags'] + i, 1)
            obs.append(flags_byte)
            
        # Battle state
        obs.append(self.read_memory(self.memory_map['in_battle'], 1))
        
        # Badges
        obs.append(self.read_memory(self.memory_map['badges'], 1))
        
        return np.array(obs, dtype=np.float32)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute action in emulator and return results
        
        Args:
            action: Integer action index
            
        Returns:
            observation: New state vector
            reward: Reward signal
            done: Episode termination flag
            info: Additional information
        """
        if not self.initialized:
            self.setup_emulator()
            
        # Map action to button press
        if action < len(self.actions) - 1:
            button = self.actions[action]
            self.press_button(button)
        
        # Advance emulator frames
        for _ in range(4):  # Run 4 frames per action
            self.core.run_frame()
            
        # Get new observation
        observation = self.get_observation()
        
        # Calculate reward (placeholder - implement based on objectives)
        reward = self.calculate_reward(observation)
        
        # Check termination
        done = False  # Implement termination conditions
        
        info = {
            'player_x': observation[0],
            'player_y': observation[1],
            'map_id': observation[2]
        }
        
        return observation, reward, done, info
    
    def press_button(self, button: str):
        """Press a GBA button"""
        button_map = {
            'A': 0x001,
            'B': 0x002,
            'Select': 0x004,
            'Start': 0x008,
            'Right': 0x010,
            'Left': 0x020,
            'Up': 0x040,
            'Down': 0x080,
            'R': 0x100,
            'L': 0x200
        }
        
        if button in button_map:
            # Press button
            self.core.set_keys(button_map[button])
            # Release after one frame
            self.core.run_frame()
            self.core.set_keys(0)
    
    def calculate_reward(self, observation: np.ndarray) -> float:
        """
        Calculate reward based on game state
        This is a placeholder - implement based on your objectives
        """
        reward = 0.0
        
        # Example: Small reward for moving
        current_pos = (observation[0], observation[1])
        if hasattr(self, 'last_pos'):
            if current_pos != self.last_pos:
                reward += 0.01
        self.last_pos = current_pos
        
        # Example: Large reward for getting badges
        badges = observation[-1]
        if hasattr(self, 'last_badges'):
            if badges > self.last_badges:
                reward += 100.0
        self.last_badges = badges
        
        return reward
    
    def reset(self) -> np.ndarray:
        """Reset environment to initial state"""
        if self.initialized:
            self.core.reset()
        else:
            self.setup_emulator()
            
        return self.get_observation()
    
    def close(self):
        """Clean up resources"""
        if self.core:
            self.core = None
        self.initialized = False
