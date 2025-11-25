"""
Training Agent - Manages team building and leveling
"""
import numpy as np
from marl_extension.marl_framework import BaseAgent

class TrainingAgent(BaseAgent):
    """Agent for training and team building"""
    
    def __init__(self):
        super().__init__("training", state_dim=48, action_dim=4)
        self.training_locations = []
        self.team_composition_target = None
        
    def preprocess_state(self, raw_obs):
        """Extract training-relevant features"""
        state = []
        
        # Team composition
        party = raw_obs.get('party', [])
        
        # Average level
        avg_level = np.mean([p.get('level', 0) for p in party]) if party else 0
        state.append(avg_level / 100.0)
        
        # Level variance (team balance)
        if len(party) > 1:
            levels = [p.get('level', 0) for p in party]
            level_variance = np.std(levels)
            state.append(level_variance / 20.0)
        else:
            state.append(0.0)
        
        # Type coverage (simplified)
        types_covered = set()
        for p in party:
            types_covered.add(p.get('type1', 0))
            types_covered.add(p.get('type2', 0))
        state.append(len(types_covered) / 18.0)  # 18 types total
        
        # Badges (determines expected level)
        badges = raw_obs.get('badges', 0)
        state.append(badges / 8.0)
        
        # Current area level (simplified)
        map_id = raw_obs.get('map_id', 0)
        area_level = self.get_area_level(map_id)
        state.append(area_level / 100.0)
        
        # Experience rate
        exp_gained = raw_obs.get('recent_exp', 0)
        state.append(min(exp_gained / 10000.0, 1.0))
        
        # Pad state
        while len(state) < self.state_dim:
            state.append(0.0)
        
        return np.array(state[:self.state_dim], dtype=np.float32)
    
    def get_reward(self, obs, action, next_obs, base_reward):
        """Calculate training-focused reward"""
        reward = base_reward
        
        # Level up rewards
        party_before = obs.get('party', [])
        party_after = next_obs.get('party', [])
        
        for i in range(min(len(party_before), len(party_after))):
            level_before = party_before[i].get('level', 0)
            level_after = party_after[i].get('level', 0)
            if level_after > level_before:
                reward += 5.0 * (level_after - level_before)
                print(f"📈 Level up! Pokemon {i} is now level {level_after}")
        
        # Team balance reward
        if len(party_after) > 1:
            levels = [p.get('level', 0) for p in party_after]
            variance = np.std(levels)
            if variance < 5:  # Well-balanced team
                reward += 1.0
        
        # New Pokemon caught
        if len(party_after) > len(party_before):
            reward += 10.0
            print("🎉 New Pokemon caught!")
        
        # Experience gain
        exp = next_obs.get('exp_gained', 0)
        reward += exp / 1000.0
        
        return reward
    
    def get_area_level(self, map_id):
        """Get expected Pokemon level for area"""
        area_levels = {
            1: 5,   # Route 1
            13: 8,  # Route 2
            59: 10, # Mt. Moon
            3: 15,  # Cerulean City
            # Add more mappings
        }
        return area_levels.get(map_id, 10)
