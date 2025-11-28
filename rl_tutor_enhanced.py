import numpy as np
import json
import random
from collections import defaultdict

print("🚀 Starting Enhanced RL-Tutor with Real Curriculum...")

# Import our enhanced components
from src.curriculum import CurriculumManager
from src.nlp_processor import SimpleNLP

class EnhancedQLearningTutor:
    def __init__(self, learning_rate=0.1, discount_factor=0.9, exploration_rate=0.2):
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.q_table = defaultdict(lambda: defaultdict(float))
        
        self.actions = [
            'ask_easy_question',
            'ask_medium_question', 
            'ask_hard_question',
            'give_hint',
            'explain_concept',
            'provide_encouragement'
        ]
        
        self.curriculum = CurriculumManager()
        self.nlp = SimpleNLP()
    
    def get_state_representation(self, user_state):
        correct_streak = min(user_state.get('consecutive_correct', 0), 3)
        wrong_streak = min(user_state.get('consecutive_wrong', 0), 3)
        confusion_level = min(user_state.get('confusion_count', 0), 2)
        return f"c{correct_streak}_w{wrong_streak}_cf{confusion_level}"
    
    def choose_action(self, state):
        state_repr = self.get_state_representation(state)
        
        if random.random() < self.exploration_rate:
            return random.choice(self.actions)
        else:
            if state_repr in self.q_table and self.q_table[state_repr]:
                return max(self.q_table[state_repr], key=self.q_table[state_repr].get)
            else:
                return random.choice(self.actions)
    
    def update_q_value(self, state, action, reward, next_state):
        state_repr = self.get_state_representation(state)
        next_state_repr = self.get_state_representation(next_state)
        
        current_q = self.q_table[state_repr][action]
        next_max = max(self.q_table[next_state_repr].values()) if self.q_table[next_state_repr] else 0
        
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * next_max - current_q
        )
        
        self.q_table[state_repr][action] = new_q
    
    def get_reward(self, user_response, action, is_confused=False):
        reward = 0
        
        if user_response.get('is_correct'):
            reward += 15  # Higher reward for correct answers
        else:
            reward -= 8   # Higher penalty for wrong answers
        
        sentiment = user_response.get('sentiment', 'neutral')
        if sentiment == 'positive':
            reward += 5
        elif sentiment == 'negative':
            reward -= 4
        
        if is_confused:
            reward -= 3
        
        # Reward appropriate teaching actions
        if action == 'give_hint' and not user_response.get('is_correct'):
            reward += 2  # Good to give hints when student is wrong
        elif action == 'explain_concept' and is_confused:
            reward += 3  # Good to explain when confused
        
        return reward

def interactive_demo():
    """Demo the trained tutor with real questions"""
    print("\n" + "="*50)
    print("🎓 RL-TUTOR INTERACTIVE DEMO")
    print("="*50)
    
    tutor = EnhancedQLearningTutor()
    tutor.exploration_rate = 0.1  # Lower exploration for demo
    
    user_state = {
        'consecutive_correct': 0,
        'consecutive_wrong': 0,
        'confusion_count': 0,
        'questions_answered': 0
    }
    
    print("\n🤖 Hello! I'm your AI tutor. I'll adapt to your learning style!")
    print("   Let's practice some math questions.\n")
    
    for i in range(8):  # Demo 8 interactions
        action = tutor.choose_action(user_state)
        
        if action.startswith('ask_'):
            difficulty = action.split('_')[1]
            question_data = tutor.curriculum.get_question(difficulty)
            
            if question_data:
                print(f"\n📚 Question {i+1}: {question_data['question']}")
                print(f"   (AI chose: {action.replace('_', ' ').title()})")
                
                # Simulate user answering (in real app, get real input)
                user_answer = input("   Your answer: ").strip()
                
                # Check answer using NLP
                is_correct = tutor.curriculum.check_answer(question_data, user_answer)
                extracted_number = tutor.nlp.extract_number(user_answer)
                
                # Analyze sentiment and confusion
                sentiment = tutor.nlp.analyze_sentiment(user_answer)
                is_confused = tutor.nlp.is_confused(user_answer)
                
                user_response = {
                    'is_correct': is_correct,
                    'sentiment': sentiment,
                    'text': user_answer
                }
                
                # Provide feedback
                if is_correct:
                    print("   ✅ Correct! Well done!")
                else:
                    correct_answer = question_data['answer']
                    print(f"   ❌ Not quite. The answer is {correct_answer}")
                
                if is_confused:
                    print("   💡 I sense you might be confused. Let me help!")
                
        elif action == 'give_hint':
            print(f"\n💡 Hint: {action}")
            user_response = {'is_correct': False, 'sentiment': 'neutral'}
            is_confused = False
            
        elif action == 'explain_concept':
            print(f"\n📖 Explanation: {action}")
            user_response = {'is_correct': False, 'sentiment': 'neutral'} 
            is_confused = True
            
        elif action == 'provide_encouragement':
            print(f"\n🌟 Encouragement: You're doing great! Keep going!")
            user_response = {'is_correct': False, 'sentiment': 'positive'}
            is_confused = False
        
        # Update state
        current_state = user_state.copy()
        
        if user_response.get('is_correct'):
            user_state['consecutive_correct'] += 1
            user_state['consecutive_wrong'] = 0
        else:
            user_state['consecutive_wrong'] += 1
            user_state['consecutive_correct'] = 0
        
        if is_confused:
            user_state['confusion_count'] = min(user_state.get('confusion_count', 0) + 1, 3)
        else:
            user_state['confusion_count'] = max(user_state.get('confusion_count', 0) - 1, 0)
        
        user_state['questions_answered'] += 1
        
        # Learning update
        reward = tutor.get_reward(user_response, action, is_confused)
        tutor.update_q_value(current_state, action, reward, user_state)
        
        print(f"   📊 Your progress: {user_state['consecutive_correct']}✅ {user_state['consecutive_wrong']}❌")
    
    print("\n🎉 Demo completed! The AI adapted to your learning patterns.")
    print("   This shows real adaptive tutoring with RL + NLP!")

if __name__ == "__main__":
    interactive_demo()