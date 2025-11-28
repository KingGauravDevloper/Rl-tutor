import random

class UserSimulator:
    def __init__(self):
        self.knowledge_level = 0.5  # 0 to 1
        self.frustration = 0.0
        self.learning_style = random.choice(['visual', 'auditory', 'kinesthetic'])
    
    def generate_response(self, question, action_taken):
        """Simulate user response based on knowledge and frustration"""
        # Base probability of correct answer based on knowledge
        base_prob = self.knowledge_level
        
        # Adjust based on action
        if action_taken == 'give_hint':
            base_prob += 0.2
        elif action_taken == 'explain_concept':
            base_prob += 0.1
        
        # Add some randomness
        base_prob += random.uniform(-0.2, 0.2)
        base_prob = max(0.1, min(0.9, base_prob))
        
        is_correct = random.random() < base_prob
        
        # Update knowledge (user learns over time)
        if is_correct:
            self.knowledge_level += 0.05
            self.frustration -= 0.1
        else:
            self.frustration += 0.1
        
        self.knowledge_level = max(0.1, min(1.0, self.knowledge_level))
        self.frustration = max(0.0, min(1.0, self.frustration))
        
        # Generate sentiment based on frustration and correctness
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