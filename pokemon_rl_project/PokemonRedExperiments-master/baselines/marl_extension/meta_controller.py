"""
Meta Controller - Coordinates all agents
Decides which agent to activate based on game context
"""
import numpy as np
from collections import deque

class MetaController:
    """High-level coordinator for multi-agent system"""
    def act(self, state, deterministic=False):
        """Select action based on current state"""
        
        # --- ADD THIS PRINT LINE ---
        print(f"🤖 ACTIVE AGENT: {self.name}")
        # ---------------------------

        # Epsilon-greedy exploration
        if not deterministic and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        
        if self.model:
            action, _ = self.model.predict(state, deterministic=deterministic)
            return action
        return np.random.randint(0, self.action_dim)
    def __init__(self, agents):
        self.agents = agents
        self.current_agent = None
        self.context_history = deque(maxlen=100)
        self.agent_performance = {name: 0.0 for name in agents.keys()}
        self.switch_cooldown = 0
        self.last_switch_step = 0
        
    def detect_context(self, obs):
        """Determine current game context"""
        contexts = []
        
        # Battle context - highest priority
        if obs.get('in_battle', False):
            return 'battle'
        
        # Check if healing needed
        party = obs.get('party', [])
        if party:
            total_hp = sum(p.get('hp', 0) for p in party)
            max_hp = sum(p.get('max_hp', 1) for p in party)
            health_ratio = total_hp / max(max_hp, 1)
            
            if health_ratio < 0.3:
                return 'healing'
        
        # Check if in maze/cave
        map_id = obs.get('map_id', 0)
        if map_id in [59, 60, 61]:  # Mt. Moon maps
            return 'maze_navigation'
        
        # Check if team needs training
        badges = obs.get('badges', 0)
        if party:
            avg_level = np.mean([p.get('level', 0) for p in party])
            expected_level = 10 + badges * 7
            if avg_level < expected_level - 5:
                return 'training'
        
        # Default to navigation
        return 'exploration'
    
    def select_agent(self, obs):
        """Choose appropriate agent for current situation"""
        context = self.detect_context(obs)
        
        # Map context to agent
        agent_map = {
            'battle': 'battle',
            'healing': 'inventory',
            'maze_navigation': 'navigation',
            'exploration': 'navigation',
            'training': 'training'
        }
        
        agent_name = agent_map.get(context, 'navigation')
        return self.agents.get(agent_name, self.agents['navigation'])
    
    def coordinate_action(self, obs):
        """Get action from appropriate agent"""
        # Select agent based on context
        selected_agent = self.select_agent(obs)
        
        # Handle agent switching
        if selected_agent != self.current_agent:
            if self.current_agent:
                print(f"Switching: {self.current_agent.name} → {selected_agent.name}")
                self.current_agent.save_context(obs)
            
            selected_agent.load_context(obs)
            self.current_agent = selected_agent
            self.last_switch_step = len(self.context_history)
        
        # Get agent-specific state
        state = selected_agent.preprocess_state(obs)
        
        # Get action from agent
        action = selected_agent.act(state)
        
        # Log context
        self.context_history.append({
            'agent': selected_agent.name,
            'context': self.detect_context(obs),
            'action': action
        })
        
        return action
    
    def update_experience(self, obs, action, reward, next_obs, done):
        """Update current agent's experience"""
        if self.current_agent:
            state = self.current_agent.preprocess_state(obs)
            next_state = self.current_agent.preprocess_state(next_obs)
            agent_reward = self.current_agent.get_reward(obs, action, next_obs, reward)
            
            self.current_agent.remember(state, action, agent_reward, next_state, done)
            
            # Update performance tracking
            self.agent_performance[self.current_agent.name] = (
                0.95 * self.agent_performance[self.current_agent.name] + 
                0.05 * agent_reward
            )
    
    def train_agents(self, batch_size=32):
        """Train all agents with sufficient experience"""
        for name, agent in self.agents.items():
            if len(agent.memory) >= batch_size:
                agent.train(batch_size)
    
    def save_all(self, path):
        """Save all agents"""
        for name, agent in self.agents.items():
            agent.save(path)
    
    def load_all(self, path):
        """Load all agents"""
        for name, agent in self.agents.items():
            agent.load(path)
    
    def get_status(self):
        """Get current system status"""
        return {
            'current_agent': self.current_agent.name if self.current_agent else None,
            'performance': dict(self.agent_performance),
            'context_history': list(self.context_history)[-10:] if self.context_history else []
        }
