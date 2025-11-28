import re

class SimpleNLP:
    def __init__(self):
        self.positive_words = ['yes', 'good', 'great', 'awesome', 'thanks', 'thank', 'cool', 'nice', 'understand', 'got it']
        self.negative_words = ['no', 'bad', 'hate', 'stupid', 'dumb', 'confused', 'don\'t understand', 'help', 'hard']
        self.confusion_words = ['what', 'how', 'why', 'explain', 'mean', 'confused']
    
    def analyze_sentiment(self, text):
        """Simple sentiment analysis"""
        text_lower = text.lower()
        
        positive_count = sum(1 for word in self.positive_words if word in text_lower)
        negative_count = sum(1 for word in self.negative_words if word in text_lower)
        
        if positive_count > negative_count:
            return 'positive'
        elif negative_count > positive_count:
            return 'negative'
        else:
            return 'neutral'
    
    def extract_number(self, text):
        """Extract numbers from text for answer checking"""
        numbers = re.findall(r'\d+', text)
        return numbers[0] if numbers else None
    
    def is_confused(self, text):
        """Check if user seems confused"""
        text_lower = text.lower()
        return any(word in text_lower for word in self.confusion_words)