"""
Inventory Agent - Manages items and resources
"""
import numpy as np
from marl_extension.marl_framework import BaseAgent

class InventoryAgent(BaseAgent):
    """Agent for managing items and healing"""
    
    def __init__(self):
        super().__init__("inventory", state_dim=32, action_dim=4)
        self.last_heal_location = None
        self.item_usage_history = []
        
    def preprocess_state(self, raw_obs):
        """Extract inventory-relevant features"""
        state = []
        
        # Party health status
        party = raw_obs.get('party', [])
        total_hp = sum(p.get('hp', 0) for p in party)
        max_hp = sum(p.get('max_hp', 1) for p in party)
        party_health_ratio = total_hp / max(max_hp, 1)
        state.append(party_health_ratio)
        
        # Number of fainted Pokemon
        fainted = sum(1 for p in party if p.get('hp', 0) == 0)
        state.append(fainted / 6.0)
        
        # Items (simplified)
        state.append(raw_obs.get('potions', 0) / 20.0)
        state.append(raw_obs.get('pokeballs', 0) / 20.0)
        state.append(raw_obs.get('revives', 0) / 10.0)
        
        # Money
        state.append(min(raw_obs.get('money', 0) / 10000.0, 1.0))
        
        # Distance to Pokemon Center (simplified)
        map_id = raw_obs.get('map_id', 0)
        distance_to_center = self.estimate_center_distance(map_id)
        state.append(distance_to_center / 100.0)
        
        # Pad state
        while len(state) < self.state_dim:
            state.append(0.0)
        
        return np.array(state[:self.state_dim], dtype=np.float32)
    
    def get_reward(self, obs, action, next_obs, base_reward):
        """Calculate resource management reward"""
        reward = base_reward
        
        # Reward for healing when needed
        party_health_before = sum(p.get('hp', 0) for p in obs.get('party', []))
        party_health_after = sum(p.get('hp', 0) for p in next_obs.get('party', []))
        
        if party_health_after > party_health_before:
            health_gained = party_health_after - party_health_before
            reward += health_gained / 100.0
            
        # Penalty for wasting items
        items_before = obs.get('potions', 0) + obs.get('revives', 0)
        items_after = next_obs.get('potions', 0) + next_obs.get('revives', 0)
        
        if items_after < items_before and party_health_after <= party_health_before:
            reward -= 1.0  # Wasted item
        
        # Reward for buying items when low
        if obs.get('potions', 0) < 5 and next_obs.get('potions', 0) >= 5:
            reward += 2.0
            
        return reward
    
    def estimate_center_distance(self, map_id):
        """Estimate distance to nearest Pokemon Center"""
        # Simplified distance mapping
        center_maps = {3: 0, 5: 0, 6: 0}  # Cities with centers
        if map_id in center_maps:
            return 0
        return 50  # Default distance
