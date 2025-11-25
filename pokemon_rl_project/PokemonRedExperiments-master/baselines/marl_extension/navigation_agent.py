"""
Navigation Agent - Specialized for exploration and pathfinding
Solves Mt. Moon and other maze-like areas
"""
import numpy as np
from collections import deque
from marl_extension.marl_framework import BaseAgent

class NavigationAgent(BaseAgent):
    """Specialized agent for exploration and navigation"""
    
    def __init__(self):
        super().__init__("navigation", state_dim=64, action_dim=4)
        self.visited_positions = set()
        self.exploration_map = {}
        self.waypoints = self.load_waypoints()
        self.loop_detector = LoopDetector()
        self.curiosity_bonus = 2.0# changed from 0.5 on 24.11.25
        self.reached_waypoints = set()
        
    def preprocess_state(self, raw_obs):
        """Extract navigation-relevant features"""
        state = []
        
        # Current position and map
        x = raw_obs.get('x_pos', 0)
        y = raw_obs.get('y_pos', 0)
        map_id = raw_obs.get('map_id', 0)
        
        state.extend([x / 255.0, y / 255.0, map_id / 100.0])  # Normalize
        
        # Movement history encoding (last 10 positions)
        history = self.loop_detector.get_position_history()
        for i in range(10):
            if i < len(history):
                state.extend([history[i][0] / 255.0, history[i][1] / 255.0])
            else:
                state.extend([0.0, 0.0])
        
        # Exploration percentage of current map
        map_key = f"map_{map_id}"
        explored = len(self.exploration_map.get(map_key, set()))
        state.append(min(explored / 1000.0, 1.0))  # Normalized exploration
        
        # Distance to nearest waypoint
        min_dist = 1.0
        for wp in self.waypoints:
            if wp['id'] not in self.reached_waypoints:
                dist = abs(x - wp['x']) + abs(y - wp['y'])
                min_dist = min(min_dist, dist / 100.0)
        state.append(min_dist)
        
        # Loop detection signal
        state.append(self.loop_detector.get_loop_score())
        
        # Pad to correct size
        while len(state) < self.state_dim:
            state.append(0.0)
        
        return np.array(state[:self.state_dim], dtype=np.float32)
    
    def get_reward(self, obs, action, next_obs, base_reward):
        """Calculate exploration-focused reward"""
        reward = base_reward
        
        # Get positions
        x = next_obs.get('x_pos', 0)
        y = next_obs.get('y_pos', 0)
        map_id = next_obs.get('map_id', 0)
        
        # Update loop detector
        self.loop_detector.update(x, y)
        
        # Exploration bonus
        pos_key = (x, y, map_id)
        if pos_key not in self.visited_positions:
            reward += self.curiosity_bonus
            self.visited_positions.add(pos_key)
            
            # Add to exploration map
            map_key = f"map_{map_id}"
            if map_key not in self.exploration_map:
                self.exploration_map[map_key] = set()
            self.exploration_map[map_key].add((x, y))
        
        # Waypoint rewards
        for waypoint in self.waypoints:
            if waypoint['id'] not in self.reached_waypoints:
                if map_id == waypoint['map'] and abs(x - waypoint['x']) <= 2 and abs(y - waypoint['y']) <= 2:
                    reward += waypoint['reward']
                    self.reached_waypoints.add(waypoint['id'])
                    print(f"🎯 Waypoint reached: {waypoint['name']}! Reward: {waypoint['reward']}")
        
        # Loop penalty
        if self.loop_detector.is_stuck():
            reward -= 1.0
            if np.random.random() < 0.1:  # Occasionally print when stuck
                print(f"⚠️ Navigation: Detected loop at ({x}, {y})")
        
        # Map transition bonus
        old_map = obs.get('map_id', 0)
        if map_id != old_map:
            reward += 4.0  # Reward for entering new areas # changed from 2 on 24.11.25
        
        return reward
    
    def act(self, state, deterministic=False):
        """Select movement action with exploration strategy"""
        # Increase exploration when stuck
        exploration_rate = self.epsilon
        if self.loop_detector.is_stuck():
            exploration_rate = min(0.5, exploration_rate * 5)
        
        if not deterministic and np.random.random() < exploration_rate:
            # Prefer unexplored directions
            return self.get_exploration_action()
        
        return super().act(state, deterministic)
    
    def get_exploration_action(self):
        """Get action that favors unexplored areas"""
        # Random with slight bias away from recent actions
        recent_actions = self.loop_detector.get_recent_actions()
        if recent_actions:
            # Avoid repeating recent actions
            weights = np.ones(4)
            for action in recent_actions[-3:]:
                weights[action] *= 0.5
            weights /= weights.sum()
            return np.random.choice(4, p=weights)
        return np.random.randint(0, 6)
    
    def load_waypoints(self):
        """Load important navigation waypoints"""
        return [
            # Mt. Moon waypoints
            {'id': 'mt_moon_entrance', 'name': 'Mt. Moon Entrance', 
             'x': 59, 'y': 7, 'map': 59, 'reward': 20},
            {'id': 'mt_moon_b1f', 'name': 'Mt. Moon B1F', 
             'x': 17, 'y': 11, 'map': 60, 'reward': 30},
            {'id': 'mt_moon_b2f', 'name': 'Mt. Moon B2F', 
             'x': 25, 'y': 9, 'map': 61, 'reward': 30},
            {'id': 'mt_moon_exit', 'name': 'Mt. Moon Exit', 
             'x': 75, 'y': 3, 'map': 59, 'reward': 100},
            
            # City waypoints
            {'id': 'cerulean_city', 'name': 'Cerulean City', 
             'x': 19, 'y': 19, 'map': 3, 'reward': 50},
            {'id': 'vermillion_city', 'name': 'Vermillion City', 
             'x': 19, 'y': 19, 'map': 5, 'reward': 50},
            {'id': 'celadon_city', 'name': 'Celadon City', 
             'x': 19, 'y': 19, 'map': 6, 'reward': 50},
            
            # Gym waypoints
            {'id': 'brock_gym', 'name': 'Brock Gym', 
             'x': 16, 'y': 3, 'map': 54, 'reward': 100},
            {'id': 'misty_gym', 'name': 'Misty Gym', 
             'x': 16, 'y': 3, 'map': 65, 'reward': 100},
        ]


class LoopDetector:
    """Detect when agent is stuck in navigation loops"""
    
    def __init__(self, window_size=50, threshold=10):
        self.position_history = deque(maxlen=window_size)
        self.action_history = deque(maxlen=window_size)
        self.threshold = threshold
        self.stuck_counter = 0
        
    def update(self, x, y, action=None):
        self.position_history.append((x, y))
        if action is not None:
            self.action_history.append(action)
    
    def is_stuck(self):
        if len(self.position_history) < 20:
            return False
        
        # Check unique positions in recent history
        recent = list(self.position_history)[-30:]
        unique_positions = len(set(recent))
        
        is_stuck = unique_positions < self.threshold
        if is_stuck:
            self.stuck_counter += 1
        else:
            self.stuck_counter = max(0, self.stuck_counter - 1)
        
        return self.stuck_counter > 5
    
    def get_loop_score(self):
        """Return continuous loop score (0=no loop, 1=definite loop)"""
        if len(self.position_history) < 20:
            return 0.0
        
        recent = list(self.position_history)[-30:]
        unique_positions = len(set(recent))
        return 1.0 - (unique_positions / len(recent))
    
    def get_position_history(self):
        return list(self.position_history)
    
    def get_recent_actions(self):
        return list(self.action_history)
