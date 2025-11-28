import numpy as np
import json
import random
from collections import defaultdict

print("🚀 Starting RL-Tutor - Complete Version...")

# Define the classes directly in main.py for now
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
            'provide_encouragement'
        ]
    
    def get_state_representation(self, user_state):
        """Convert user state to a discrete state representation"""
        correct_streak = min(user_state.get('consecutive_correct', 0), 3)
        wrong_streak = min(user_state.get('consecutive_wrong', 0), 3)
        return f"c{correct_streak}_w{wrong_streak}"
    
    def choose_action(self, state):
        """Choose action using epsilon-greedy policy"""
        state_repr = self.get_state_representation(state)
        
        if random.random() < self.exploration_rate:
            return random.choice(self.actions)
        else:
            if state_repr in self.q_table and self.q_table[state_repr]:
                return max(self.q_table[state_repr], key=self.q_table[state_repr].get)
            else:
                return random.choice(self.actions)
    
    def update_q_value(self, state, action, reward, next_state):
        """Update Q-value using Q-learning formula"""
        state_repr = self.get_state_representation(state)
        next_state_repr = self.get_state_representation(next_state)
        
        current_q = self.q_table[state_repr][action]
        next_max = max(self.q_table[next_state_repr].values()) if self.q_table[next_state_repr] else 0
        
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * next_max - current_q
        )
        
        self.q_table[state_repr][action] = new_q
    
    def get_reward(self, user_response, action):
        """Calculate reward based on user response and action taken"""
        reward = 0
        
        if user_response.get('is_correct'):
            reward += 10
        else:
            reward -= 5
        
        if user_response.get('sentiment') == 'positive':
            reward += 3
        elif user_response.get('sentiment') == 'negative':
            reward -= 2
        
        return reward

class UserSimulator:
    def __init__(self):
        self.knowledge_level = 0.5
        self.frustration = 0.0
    
    def generate_response(self, question, action_taken):
        base_prob = self.knowledge_level
        
        if action_taken == 'give_hint':
            base_prob += 0.2
        elif action_taken == 'explain_concept':
            base_prob += 0.1
        
        base_prob += random.uniform(-0.2, 0.2)
        base_prob = max(0.1, min(0.9, base_prob))
        
        is_correct = random.random() < base_prob
        
        if is_correct:
            self.knowledge_level += 0.05
            self.frustration -= 0.1
        else:
            self.frustration += 0.1
        
        self.knowledge_level = max(0.1, min(1.0, self.knowledge_level))
        self.frustration = max(0.0, min(1.0, self.frustration))
        
        if self.frustration > 0.7:
            sentiment = 'negative'
        elif is_correct:
            sentiment = 'positive'
        else:
            sentiment = 'neutral'
        
        return {
            'is_correct': is_correct,
            'sentiment': sentiment,
            'text': f"Simulated response (correct: {is_correct})"
        }

def main():
    print("🤖 Initializing RL-Tutor...")
    
    # Initialize tutor and simulated user
    tutor = QLearningTutor()
    user_sim = UserSimulator()
    
    # Training parameters
    episodes = 1000
    print(f"📚 Training for {episodes} episodes...")
    
    for episode in range(episodes):
        # Initialize user state for this episode
        user_state = {
            'consecutive_correct': 0,
            'consecutive_wrong': 0,
            'questions_answered': 0
        }
        
        episode_reward = 0
        steps = 0
        max_steps = 20
        
        while steps < max_steps:
            # Tutor chooses action based on current state
            action = tutor.choose_action(user_state)
            
            # Generate appropriate message based on action
            if action.startswith('ask_'):
                difficulty = action.split('_')[1]
                message = f"Asking {difficulty} question..."
            elif action == 'give_hint':
                message = "Providing a hint..."
            elif action == 'explain_concept':
                message = "Explaining the concept..."
            elif action == 'provide_encouragement':
                message = "Providing encouragement..."
            else:
                message = f"Taking action: {action}"
            
            # Simulate user response
            user_response = user_sim.generate_response(message, action)
            
            # Store current state before update
            current_state = user_state.copy()
            
            # Update user state based on response
            if user_response['is_correct']:
                user_state['consecutive_correct'] += 1
                user_state['consecutive_wrong'] = 0
            else:
                user_state['consecutive_wrong'] += 1
                user_state['consecutive_correct'] = 0
            
            user_state['questions_answered'] += 1
            
            # Calculate reward
            reward = tutor.get_reward(user_response, action)
            episode_reward += reward
            
            # Tutor updates its knowledge
            tutor.update_q_value(current_state, action, reward, user_state)
            
            steps += 1
            
            # Early termination conditions
            if user_state['consecutive_correct'] >= 5:
                break
            if user_state['consecutive_wrong'] >= 5:
                break
        
        # Progress reporting
        if (episode + 1) % 100 == 0:
            avg_reward = episode_reward / max(steps, 1)
            print(f"📊 Episode {episode + 1}: Total Reward = {episode_reward:.1f}, Avg Reward = {avg_reward:.2f}")
    
    print("\n🎓 Training completed!")
    print("\n📈 Learned Teaching Strategies:")
    
    # Show learned policies for different states
    state_descriptions = {
        'c0_w0': "Starting fresh",
        'c1_w0': "1 correct in a row", 
        'c2_w0': "2 correct in a row",
        'c3_w0': "3+ correct in a row",
        'c0_w1': "1 wrong in a row",
        'c0_w2': "2 wrong in a row", 
        'c0_w3': "3+ wrong in a row"
    }
    
    for state, description in state_descriptions.items():
        if state in tutor.q_table and tutor.q_table[state]:
            best_action = max(tutor.q_table[state].items(), key=lambda x: x[1])
            action_name = best_action[0].replace('_', ' ').title()
            print(f"   {description:20} → {action_name:20} (confidence: {best_action[1]:.2f})")
        else:
            print(f"   {description:20} → Exploring strategies...")
    
    # Save the trained model
    try:
        import pickle
        with open('trained_tutor.pkl', 'wb') as f:
            q_table_dict = {k: dict(v) for k, v in tutor.q_table.items()}
            pickle.dump(q_table_dict, f)
        print(f"\n💾 Saved trained model with {len(tutor.q_table)} learned states")
    except Exception as e:
        print(f"\n⚠️  Note: Could not save model: {e}")
    
    print("\n✨ RL-Tutor is ready to teach!")
    print("   The AI has learned when to ask easy vs hard questions,")
    print("   when to give hints, and when to explain concepts!")

if __name__ == "__main__":
    main()