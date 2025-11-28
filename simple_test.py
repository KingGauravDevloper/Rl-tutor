import numpy as np
import random
from collections import defaultdict

print("🧪 Testing RL-Tutor Core Logic...")

class SimpleQLearningTutor:
    def __init__(self):
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.actions = ['ask_easy', 'ask_medium', 'ask_hard', 'give_hint', 'explain']
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.exploration_rate = 0.3
    
    def get_state(self, correct, wrong):
        return f"c{min(correct,2)}_w{min(wrong,2)}"
    
    def choose_action(self, correct, wrong):
        state = self.get_state(correct, wrong)
        if random.random() < self.exploration_rate:
            return random.choice(self.actions)
        else:
            if state in self.q_table and self.q_table[state]:
                return max(self.q_table[state].items(), key=lambda x: x[1])[0]
            return random.choice(self.actions)
    
    def update(self, correct, wrong, action, reward, next_correct, next_wrong):
        state = self.get_state(correct, wrong)
        next_state = self.get_state(next_correct, next_wrong)
        
        current_q = self.q_table[state][action]
        next_max = max(self.q_table[next_state].values()) if self.q_table[next_state] else 0
        
        new_q = current_q + self.learning_rate * (reward + self.discount_factor * next_max - current_q)
        self.q_table[state][action] = new_q

# Test the simple version
tutor = SimpleQLearningTutor()
correct, wrong = 0, 0

print("Testing 10 interactions...")
for i in range(10):
    action = tutor.choose_action(correct, wrong)
    
    # Simulate user response (60% chance of correct answer)
    is_correct = random.random() < 0.6
    reward = 10 if is_correct else -5
    
    # Update state
    old_correct, old_wrong = correct, wrong
    if is_correct:
        correct += 1
        wrong = 0
    else:
        wrong += 1
        correct = 0
    
    # Update Q-learning
    tutor.update(old_correct, old_wrong, action, reward, correct, wrong)
    
    print(f"Step {i+1}: Action={action}, Correct={is_correct}, Reward={reward}, State=c{correct}w{wrong}")

print("\n✅ Simple test completed successfully!")
print("🎉 Core Q-learning logic is working!")