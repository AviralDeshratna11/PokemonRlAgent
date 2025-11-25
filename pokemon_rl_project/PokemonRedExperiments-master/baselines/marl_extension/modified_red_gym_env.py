"""
Modified Red Gym Environment for MARL
Extends the base environment with enhanced observations
"""
import numpy as np
from red_gym_env import RedGymEnv

class MARLRedGymEnv(RedGymEnv):
    """Extended environment for MARL training"""
    
    def __init__(self, config):
        self.extra_mem = {
            'x_pos': 0xD362,
            'y_pos': 0xD361,
            'map_id': 0xD35E,
            'w_p_coords': 0xD360, # Optional: checks if strictly matching specific sub-pixel
            'h_p_coords': 0xD361,  # Optional
            'badges': 0xD356,
            'money': [0xD347, 0xD348, 0xD349],
            'battle_type': 0xD057,    # Checks if we are in a wild/trainer battle
            'enemy_level': 0xCFF3,    # Level of the opposing Pokemon
            'enemy_hp': 0xCFE6,       # Current HP of enemy
            'enemy_max_hp': 0xCFE8,
            'party_count': 0xD163,     # Number of Pokemon in party
            'start_menu': 0xD355,
        }
        super().__init__(config)
        print(f"🎮 Action Space Size: {self.action_space.n}")
        
        # Additional memory addresses for enhanced observation
        self.extra_mem = {
            'x_pos': 0xD362,
            'y_pos': 0xD361,
            'map_id': 0xD35E,
            'badges': 0xD356,
            'money': [0xD347, 0xD348, 0xD349],  # 3 bytes for money
            'battle_type': 0xD057,
            'in_battle': 0xD057,
            'party_count': 0xD163,
            'enemy_hp': [0xCFE6, 0xCFE7],
            'enemy_level': 0xCFF3,
            'enemy_type1': 0xCFEA,
            'enemy_type2': 0xCFEB
        }
        
        self.last_obs = None
        
    def step(self, action):
        """Extended step with enhanced observation"""
        # Unpack 5 values instead of 4
        obs, reward, terminated, truncated, info = super().step(action)
        
        done = terminated or truncated
        
        # Enhance observation
        enhanced_obs = self.get_enhanced_observation()
        enhanced_obs['base_obs'] = obs
        
        # Add to info
        info.update(enhanced_obs)
        
        self.last_obs = enhanced_obs
        reward -= 0.001
        return enhanced_obs, reward, done, info
    
    def reset(self):
        """Reset with enhanced observation"""
        obs = super().reset()
        enhanced_obs = self.get_enhanced_observation()
        enhanced_obs['base_obs'] = obs
        self.last_obs = enhanced_obs
        return enhanced_obs
    
    def get_enhanced_observation(self):
        """Get comprehensive observation for MARL"""
        obs = {}
        
        # Position info
        obs['x_pos'] = self.read_m(self.extra_mem['x_pos'])
        obs['y_pos'] = self.read_m(self.extra_mem['y_pos'])
        obs['map_id'] = self.read_m(self.extra_mem['map_id'])
        
        # Progress info
        obs['badges'] = bin(self.read_m(self.extra_mem['badges'])).count('1')
        
        # Money (3 bytes, BCD format)
        money_bytes = [self.read_m(addr) for addr in self.extra_mem['money']]
        obs['money'] = self.bcd_to_int(money_bytes)
        
        # Battle info
        battle_type = self.read_m(self.extra_mem['battle_type'])
        obs['in_battle'] = battle_type != 0
        obs['battle_type'] = battle_type
        
        if obs['in_battle']:
            obs['enemy'] = {
                'hp': self.read_hp(self.extra_mem['enemy_hp']),
                'level': self.read_m(self.extra_mem['enemy_level']),
                'type1': self.read_m(self.extra_mem['enemy_type1']),
                'type2': self.read_m(self.extra_mem['enemy_type2'])
            }
        
        # Party info
        obs['party'] = self.get_party_data()
        
        # Items (simplified)
        obs['potions'] = self.count_item(0x14)  # Potion ID
        obs['pokeballs'] = self.count_item(0x04)  # Pokeball ID
        obs['revives'] = self.count_item(0x0F)  # Revive ID
        
        return obs
    
    def get_party_data(self):
        """Get detailed party data"""
        party = []
        party_count = min(self.read_m(self.extra_mem['party_count']), 6)
        
        for i in range(party_count):
            base_addr = 0xD164 + (i * 44)  # Each Pokemon is 44 bytes
            pokemon = {
                'species': self.read_m(base_addr),
                'hp': self.read_hp([base_addr + 1, base_addr + 2]),
                'level': self.read_m(base_addr + 33),
                'max_hp': self.read_hp([base_addr + 34, base_addr + 35]),
                'type1': self.read_m(base_addr + 5),
                'type2': self.read_m(base_addr + 6),
                'status': self.read_m(base_addr + 4),
            }
            party.append(pokemon)
        
        return party
    
    def read_hp(self, addresses):
        """Read 2-byte HP value"""
        # Fix: Handle case where input is a single int address
        if isinstance(addresses, int):
            # HP is Big-Endian: High byte at addr, Low byte at addr+1
            return (self.read_m(addresses) << 8) | self.read_m(addresses + 1)
        else:
            # Fallback for list input
            return (self.read_m(addresses[0]) << 8) | self.read_m(addresses[1])
    
    def bcd_to_int(self, bcd_bytes):
        """Convert BCD bytes to integer"""
        result = 0
        for byte in bcd_bytes:
            result = result * 100 + (byte >> 4) * 10 + (byte & 0x0F)
        return result
    
    def count_item(self, item_id):
        """Count quantity of specific item"""
        # Simplified - would need actual item bag addresses
        return np.random.randint(0, 10)
