"""
Battle Agent - Specialized for Pokemon battles
Handles type matchups, move selection, and battle strategy
"""
import numpy as np
from marl_extension.marl_framework import BaseAgent

class BattleAgent(BaseAgent):
    """Specialized agent for Pokemon battles"""
    
    def __init__(self):
        super().__init__("battle", state_dim=128, action_dim=9)
        self.type_effectiveness = self.load_type_chart()
        self.battle_history = []
        
    def preprocess_state(self, raw_obs):
        """Extract battle-relevant features"""
        state = []
        
        # Check if in battle
        in_battle = raw_obs.get('in_battle', False)
        state.append(float(in_battle))
        
        if not in_battle:
            # Not in battle, return zeros
            return np.zeros(self.state_dim, dtype=np.float32)
        
        # Party Pokemon stats (simplified)
        party = raw_obs.get('party', [])
        for i in range(6):
            if i < len(party):
                pkmn = party[i]
                state.extend([
                    pkmn.get('hp', 0) / max(pkmn.get('max_hp', 1), 1),
                    pkmn.get('level', 0) / 100.0,
                    pkmn.get('status', 0) / 7.0,  # Normalized status
                ])
            else:
                state.extend([0.0, 0.0, 0.0])
        
        # Enemy Pokemon stats
        enemy = raw_obs.get('enemy', {})
        state.extend([
            enemy.get('hp', 0) / max(enemy.get('max_hp', 1), 1),
            enemy.get('level', 0) / 100.0,
            enemy.get('type1', 0) / 20.0,  # Normalized type ID
            enemy.get('type2', 0) / 20.0,
        ])
        
        # Battle context
        state.append(raw_obs.get('battle_type', 0) / 3.0)  # Wild/trainer/gym
        
        # Move PP availability (simplified)
        for i in range(4):
            pp = raw_obs.get(f'move_{i}_pp', 0)
            state.append(pp / 40.0)  # Normalized PP
        
        # Pad to correct size
        while len(state) < self.state_dim:
            state.append(0.0)
        
        return np.array(state[:self.state_dim], dtype=np.float32)
    
    def get_reward(self, obs, action, next_obs, base_reward):
        """Calculate battle-focused reward"""
        reward = base_reward
        
        # Check battle outcomes
        if not obs.get('in_battle', False):
            return reward
        
        # Victory bonus
        if not next_obs.get('in_battle', False) and obs.get('in_battle', False):
            # Battle ended
            if next_obs.get('battle_won', False):
                reward += 10.0
                print("🏆 Battle won!")
                
                # Gym battle bonus
                if obs.get('battle_type') == 2:  # Gym battle
                    reward += 20.0
                    print("🥇 Gym battle victory!")
        
        # HP preservation
        party_hp_before = sum(p.get('hp', 0) for p in obs.get('party', []))
        party_hp_after = sum(p.get('hp', 0) for p in next_obs.get('party', []))
        
        if party_hp_before > 0:
            hp_ratio = party_hp_after / party_hp_before
            reward += hp_ratio * 2.0
        
        # Enemy damage bonus
        enemy_hp_before = obs.get('enemy', {}).get('hp', 0)
        enemy_hp_after = next_obs.get('enemy', {}).get('hp', 0)
        
        damage_dealt = max(0, enemy_hp_before - enemy_hp_after)
        reward += damage_dealt / 100.0
        
        # Experience gain
        exp_gain = next_obs.get('exp_gained', 0)
        reward += exp_gain / 1000.0
        
        return reward
    
    def act(self, state, deterministic=False):
        """Select battle action"""
        # Simple heuristic if model not trained
        if not self.model:
            # Check if in battle
            if state[0] == 0:  # Not in battle
                return 0  # Default action
            
            # Simple battle logic
            # If current Pokemon low HP
            if state[1] < 0.3:  # First Pokemon HP < 30%
                # Check if other Pokemon available
                for i in range(1, 6):
                    if state[1 + i*3] > 0.5:  # Another Pokemon has >50% HP
                        return 5  # Switch Pokemon
            
            # Otherwise use strongest move (simplified)
            return np.random.randint(0, 6)  # Random attack
       
        return super().act(state, deterministic)
    
    def load_type_chart(self):
        """Load Pokemon type effectiveness chart"""
        # Simplified type chart
        return {
            'water': {'fire': 2.0, 'rock': 2.0, 'grass': 0.5},
            'fire': {'grass': 2.0, 'ice': 2.0, 'water': 0.5},
            'grass': {'water': 2.0, 'rock': 2.0, 'fire': 0.5},
            'electric': {'water': 2.0, 'flying': 2.0, 'ground': 0.0},
            # Add more types as needed
        }
