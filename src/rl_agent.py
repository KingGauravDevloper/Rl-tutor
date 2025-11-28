import numpy as np
import json
import random
from collections import defaultdict

class QLearningTutor:
    def __init__(self, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.3):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        
        # Q-table: state -> (action -> value)
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        # Define possible actions
        self.actions = [
            'ask_easy_question',
            'ask_medium_question', 
            'ask_hard_question',
            'give_hint',
            'explain_concept',
            'move_to_next_topic',
            'provide_encouragement'
        ]
        
        # Load curriculum
        with open('data/math_curriculum.json', 'r') as f:
            self.curriculum = json.load(f)
    
    def get_state_representation(self, user_state):
        """Convert user state to a discrete state representation"""
        # Simple state representation for Phase 1
        correct_streak = min(user_state['consecutive_correct'], 3)
        wrong_streak = min(user_state['consecutive_wrong'], 3)
        progress = min(user_state['questions_answered'] // 5, 2)  # 0,1,2
        
        return f"c{correct_streak}_w{wrong_streak}_p{progress}"
    
    def choose_action(self, state):
        """Choose action using epsilon-greedy policy"""
        state_repr = self.get_state_representation(state)
        
        if random.random() < self.exploration_rate:
            # Explore: random action
            return random.choice(self.actions)
        else:
            # Exploit: best known action
            if state_repr in self.q_table and self.q_table[state_repr]:
                return max(self.q_table[state_repr], key=self.q_table[state_repr].get)
            else:
                return random.choice(self.actions)
    
    def update_q_value(self, state, action, reward, next_state):
        """Update Q-value using Q-learning formula"""
        state_repr = self.get_state_representation(state)
        next_state_repr = self.get_state_representation(next_state)
        
        # Get current Q-value
        current_q = self.q_table[state_repr][action]
        
        # Get maximum Q-value for next state
        next_max = max(self.q_table[next_state_repr].values()) if self.q_table[next_state_repr] else 0
        
        # Q-learning formula
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * next_max - current_q
        )
        
        self.q_table[state_repr][action] = new_q
    
    def get_reward(self, user_response, action):
        """Calculate reward based on user response and action taken"""
        reward = 0
        
        # Reward for correct answers
        if user_response.get('is_correct'):
            reward += 10
        
        # Penalty for wrong answers
        if user_response.get('is_correct') is False:
            reward -= 5
        
        # Reward for positive feedback
        if user_response.get('sentiment') == 'positive':
            reward += 3
        elif user_response.get('sentiment') == 'negative':
            reward -= 2
        
        # Small penalty for using hints unnecessarily
        if action == 'give_hint' and user_response.get('is_correct'):
            reward -= 1
        
        # Reward for appropriate difficulty progression
        if action in ['ask_easy_question', 'ask_medium_question', 'ask_hard_question']:
            if user_response.get('is_correct'):
                reward += 2
        
        return reward