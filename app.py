import streamlit as st
import pandas as pd
import numpy as np
from collections import defaultdict
import random
import json
import time

# Import our RL-Tutor components
from src.curriculum import CurriculumManager
from src.nlp_processor import SimpleNLP

st.set_page_config(
    page_title="Multi-Subject AI Tutor - RL + NLP + Gemini", 
    page_icon="🎓", 
    layout="wide",
    initial_sidebar_state="expanded"
)

class StreamlitTutor:
    def __init__(self):
        self.curriculum = CurriculumManager(use_gemini=True)
        self.nlp = SimpleNLP()
        self.initialize_session_state()
    
    def initialize_session_state(self):
        # Initialize all session state variables with defaults
        defaults = {
            'user_state': {
                'consecutive_correct': 0,
                'consecutive_wrong': 0,
                'confusion_count': 0,
                'questions_answered': 0,
                'total_correct': 0,
                'total_wrong': 0,
                'session_start': time.time(),
                'current_subject': 'mathematics',
                'subject_progress': {},
                'learning_path': [],
                # NEW: Performance tracking metrics
                'response_times': [],  # Track time taken for answers
                'current_difficulty': 'medium',  # Current difficulty level
                'performance_score': 0.5,  # 0-1 score of student performance
                'consecutive_easy_correct': 0,  # Track easy question performance
                'consecutive_hard_wrong': 0,    # Track hard question performance
                'adaptation_history': []        # Track difficulty changes
            },
            'question_variety_tracker': {
                'recent_questions': [],
                'topic_rotation': {},
                'difficulty_mix': {'easy': 0, 'medium': 0, 'hard': 0},
                'last_topic_change': time.time()
            },
            'q_table': defaultdict(lambda: defaultdict(float)),
            'conversation_history': [],
            'current_question': None,
            'last_action': None,
            'learning_history': [],
            'show_tutorial': True,
            'subject_selected': False,
            'available_subjects': self.curriculum.get_available_subjects(),  # This will be initialized first
            'question_start_time': None,  # Track when question was presented
            'current_difficulty_setting': 'adaptive'  # User's difficulty preference
        }
        
        # First, initialize all the default values
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value
        
        # Now initialize subject progress using the available_subjects we just set
        # Use the session state version that's now guaranteed to exist
        for subject in st.session_state.available_subjects:
            if subject not in st.session_state.user_state['subject_progress']:
                st.session_state.user_state['subject_progress'][subject] = {
                    'questions_answered': 0,
                    'correct_answers': 0,
                    'accuracy': 0.0,
                    'last_activity': None,
                    'difficulty_level': 'medium',
                    'performance_trend': 'stable'
                }

    def get_state_representation(self, user_state):
        """Enhanced state representation with performance metrics"""
        correct_streak = min(user_state.get('consecutive_correct', 0), 3)
        wrong_streak = min(user_state.get('consecutive_wrong', 0), 3)
        confusion_level = min(user_state.get('confusion_count', 0), 2)
        current_subject = user_state.get('current_subject', 'mathematics')[:3]
        
        # Add performance-based state components
        performance_tier = self.get_performance_tier(user_state)
        difficulty_tier = self.get_difficulty_tier(user_state.get('current_difficulty', 'medium'))
        
        return f"c{correct_streak}_w{wrong_streak}_cf{confusion_level}_sub{current_subject}_perf{performance_tier}_diff{difficulty_tier}"
    
    def get_performance_tier(self, user_state):
        """Convert performance score to discrete tier"""
        performance = user_state.get('performance_score', 0.5)
        if performance > 0.8:
            return 3  # Excellent
        elif performance > 0.6:
            return 2  # Good
        elif performance > 0.4:
            return 1  # Average
        else:
            return 0  # Needs help
    
    def get_difficulty_tier(self, difficulty):
        """Convert difficulty to numeric tier"""
        difficulty_map = {'easy': 0, 'medium': 1, 'hard': 2}
        return difficulty_map.get(difficulty, 1)
    
    def calculate_performance_score(self, is_correct, response_time, question_difficulty):
        """Calculate comprehensive performance score"""
        # Base score from correctness
        correctness_score = 1.0 if is_correct else 0.0
        
        # Time efficiency score (normalized)
        max_expected_time = self.get_expected_time(question_difficulty)
        time_score = max(0, 1 - (response_time / max_expected_time)) if response_time > 0 else 0.5
        
        # Difficulty weight
        difficulty_weight = {'easy': 0.7, 'medium': 1.0, 'hard': 1.3}
        weight = difficulty_weight.get(question_difficulty, 1.0)
        
        # Combine scores
        performance = (correctness_score * 0.7 + time_score * 0.3) * weight
        
        return min(max(performance, 0), 1)  # Clamp between 0-1
    
    def get_expected_time(self, difficulty):
        """Get expected time limits for each difficulty (in seconds)"""
        time_limits = {
            'easy': 30,   # 30 seconds for easy questions
            'medium': 60, # 60 seconds for medium questions  
            'hard': 120   # 120 seconds for hard questions
        }
        return time_limits.get(difficulty, 60)
    
    def choose_action(self, state, exploration_rate=0.2):
        """Enhanced action selection with adaptive difficulty"""
        state_repr = self.get_state_representation(state)
        
        # Available actions with difficulty levels
        actions = [
            'ask_easy_question', 'ask_medium_question', 'ask_hard_question', 
            'give_hint', 'explain_concept', 'provide_encouragement'
        ]
        
        if random.random() < exploration_rate:
            # Explore: prefer difficulty-appropriate questions
            performance_tier = int(state_repr.split('_perf')[-1][0])
            if performance_tier >= 2:  # Good or excellent performance
                action = random.choice(['ask_medium_question', 'ask_hard_question'])
            elif performance_tier <= 1:  # Average or needs help
                action = random.choice(['ask_easy_question', 'ask_medium_question'])
            else:
                action = random.choice(actions)
        else:
            # Exploit: use learned Q-values
            if state_repr in st.session_state.q_table and st.session_state.q_table[state_repr]:
                action = max(st.session_state.q_table[state_repr].items(), key=lambda x: x[1])[0]
            else:
                # Default to medium difficulty for new states
                action = 'ask_medium_question'
        
        st.session_state.last_action = action
        return action
    
    def update_difficulty_based_on_performance(self, is_correct, response_time, current_difficulty):
        """Intelligent difficulty adaptation based on multiple factors"""
        user_state = st.session_state.user_state
        
        # Calculate performance for this question
        performance = self.calculate_performance_score(is_correct, response_time, current_difficulty)
        
        # Update running performance score (exponential moving average)
        user_state['performance_score'] = (
            0.7 * user_state.get('performance_score', 0.5) + 0.3 * performance
        )
        
        # Track streaks for adaptation logic
        if is_correct:
            user_state['consecutive_correct'] += 1
            user_state['consecutive_wrong'] = 0
            
            if current_difficulty == 'easy':
                user_state['consecutive_easy_correct'] += 1
            else:
                user_state['consecutive_easy_correct'] = 0
        else:
            user_state['consecutive_wrong'] += 1
            user_state['consecutive_correct'] = 0
            
            if current_difficulty == 'hard':
                user_state['consecutive_hard_wrong'] += 1
            else:
                user_state['consecutive_hard_wrong'] = 0
        
        # Adaptive difficulty logic
        new_difficulty = current_difficulty
        
        # Increase difficulty conditions
        if (user_state['consecutive_correct'] >= 3 or 
            (current_difficulty == 'easy' and user_state['consecutive_easy_correct'] >= 2) or
            (performance > 0.8 and response_time < self.get_expected_time(current_difficulty) * 0.5)):
            
            if current_difficulty == 'easy':
                new_difficulty = 'medium'
            elif current_difficulty == 'medium':
                new_difficulty = 'hard'
        
        # Decrease difficulty conditions  
        elif (user_state['consecutive_wrong'] >= 2 or
              (current_difficulty == 'hard' and user_state['consecutive_hard_wrong'] >= 2) or
              (performance < 0.3 and response_time > self.get_expected_time(current_difficulty) * 1.5)):
            
            if current_difficulty == 'hard':
                new_difficulty = 'medium'
            elif current_difficulty == 'medium':
                new_difficulty = 'easy'
        
        # Record adaptation
        if new_difficulty != current_difficulty:
            user_state['adaptation_history'].append({
                'timestamp': time.time(),
                'from_difficulty': current_difficulty,
                'to_difficulty': new_difficulty,
                'reason': f"Performance: {performance:.2f}, Correct: {is_correct}, Time: {response_time}s"
            })
            
            # Add notification about difficulty change
            difficulty_messages = {
                ('easy', 'medium'): "🎯 **Great progress!** Let's try some more challenging questions.",
                ('medium', 'hard'): "🚀 **Excellent work!** Time for some advanced challenges.",
                ('hard', 'medium'): "📚 **Let's consolidate** these concepts with some practice questions.",
                ('medium', 'easy'): "🔍 **Let's build confidence** with some foundational practice."
            }
            
            message = difficulty_messages.get((current_difficulty, new_difficulty), 
                     f"🔄 **Difficulty adjusted** from {current_difficulty} to {new_difficulty}")
            
            st.session_state.conversation_history.append({
                'type': 'tutor',
                'content': message
            })
        
        user_state['current_difficulty'] = new_difficulty
        return new_difficulty
    
    def get_reward(self, user_response, action, is_confused=False):
        reward = 0
        
        if user_response.get('is_correct'):
            reward += 15
        else:
            reward -= 8
        
        sentiment = user_response.get('sentiment', 'neutral')
        if sentiment == 'positive':
            reward += 5
        elif sentiment == 'negative':
            reward -= 4
        
        if is_confused:
            reward -= 3
        
        # Strategic rewards
        if action == 'give_hint' and not user_response.get('is_correct'):
            reward += 2
        elif action == 'explain_concept' and is_confused:
            reward += 3
        elif action == 'provide_encouragement' and user_response.get('sentiment') == 'negative':
            reward += 2
        
        return reward
    
    def update_q_value(self, state, action, reward, next_state, learning_rate=0.1, discount_factor=0.9):
        state_repr = self.get_state_representation(state)
        next_state_repr = self.get_state_representation(next_state)
        
        current_q = st.session_state.q_table[state_repr][action]
        next_max = max(st.session_state.q_table[next_state_repr].values()) if st.session_state.q_table[next_state_repr] else 0
        
        new_q = current_q + learning_rate * (reward + discount_factor * next_max - current_q)
        st.session_state.q_table[state_repr][action] = new_q
        
        # Record learning step
        st.session_state.learning_history.append({
            'timestamp': time.time(),
            'state': state_repr,
            'action': action,
            'reward': reward,
            'next_state': next_state_repr,
            'new_q_value': new_q,
            'subject': st.session_state.user_state['current_subject']
        })

def start_new_question(tutor):
    # Set question start time for response time tracking
    st.session_state.question_start_time = time.time()
    
    user_state = st.session_state.user_state
    current_subject = user_state['current_subject']
    
    # Get AI-chosen action (respects user's difficulty preference if not adaptive)
    user_difficulty = st.session_state.get('current_difficulty_setting', 'adaptive')
    
    if user_difficulty == 'adaptive':
        # Use RL to choose difficulty
        action = tutor.choose_action(user_state)
    else:
        # Use user-selected difficulty
        action = f'ask_{user_difficulty}_question'
    
    if action.startswith('ask_'):
        # Extract difficulty from action
        difficulty = action.split('_')[1]
        
        # Get student performance level for context
        performance_level = user_state.get('performance_score', 0.5)
        
        # Generate unique, challenging question
        question_data = tutor.curriculum.get_question(
            difficulty=difficulty,
            subject=current_subject,
            student_level=performance_level
        )
        
        if question_data:
            st.session_state.current_question = question_data
            
            # Create engaging question presentation
            difficulty_emojis = {'easy': '🌱', 'medium': '🎯', 'hard': '🚀'}
            emoji = difficulty_emojis.get(difficulty, '❓')
            
            message = f"{emoji} **{current_subject.title()} Challenge ({difficulty.title()}):**\n\n**{question_data['question']}**"
            
            # Add thinking prompts based on difficulty
            thinking_prompts = {
                'easy': "💭 Take a moment to think this through...",
                'medium': "🧠 This one requires some careful thinking...", 
                'hard': "🚀 Challenge yourself with this advanced problem..."
            }
            message += f"\n\n{thinking_prompts.get(difficulty, '💭 Think carefully...')}"
            
            # Add context about why this question was chosen
            if len(user_state.get('adaptation_history', [])) > 0:
                last_adaptation = user_state['adaptation_history'][-1]
                if time.time() - last_adaptation['timestamp'] < 60:  # Recent adaptation
                    message += f"\n\n💡 *Based on your recent performance, I've adjusted the difficulty to help you grow!*"
            
            st.session_state.conversation_history.append({
                'type': 'tutor', 
                'content': message
            })
            st.rerun()
    else:
        # Handle teaching actions (hints, explanations, encouragement)
        if action == 'give_hint':
            # Provide more specific hints based on subject
            hint_templates = {
                'mathematics': "🔢 **Math Strategy**: Break the problem into smaller steps. What's the main operation needed?",
                'science': "🔬 **Science Tip**: Think about the scientific principles involved.",
                'history': "📜 **History Approach**: Consider the historical context and key events.",
                'geography': "🌍 **Geography Hint**: Think about locations, features, and relationships.",
                'english': "📖 **English Tip**: Focus on language structure and meaning.",
                'computer_science': "💻 **CS Strategy**: Break it down into logical steps."
            }
            message = hint_templates.get(current_subject, "💡 Think about the key concepts and approach it step by step.")
            
        elif action == 'explain_concept':
            # Generate concept explanation based on recent performance
            recent_wrong = [q for q in user_state.get('learning_path', [])[-3:] 
                          if not q.get('is_correct', True)]
            if recent_wrong:
                topic = recent_wrong[-1].get('topic', 'key concepts')
                message = f"📖 **Let's review {topic}**: This is an important foundation for solving more complex problems."
            else:
                message = f"📖 **{current_subject.title()} Concept Focus**: Let's strengthen your understanding of core principles."
                
        elif action == 'provide_encouragement':
            performance = user_state.get('performance_score', 0.5)
            if performance > 0.7:
                message = f"🌟 **Great momentum!** Your problem-solving skills in {current_subject} are really developing well."
            elif performance > 0.4:
                message = f"💪 **Good progress!** You're building solid understanding in {current_subject} - keep going!"
            else:
                message = f"🌱 **Learning takes time!** Every challenge in {current_subject} makes you stronger. You've got this!"
        
        st.session_state.conversation_history.append({
            'type': 'tutor', 
            'content': message
        })
        st.rerun()

def process_answer(tutor, user_answer):
    if not user_answer.strip():
        st.warning("Please enter an answer!")
        return
    
    question_data = st.session_state.current_question
    current_subject = st.session_state.user_state['current_subject']
    current_difficulty = question_data.get('difficulty', 'medium')
    
    # Calculate response time
    response_time = 0
    if st.session_state.question_start_time:
        response_time = time.time() - st.session_state.question_start_time
        st.session_state.question_start_time = None
    
    # Get conversation context for better analysis
    conversation_context = " ".join([msg['content'] for msg in st.session_state.conversation_history[-3:]])
    
    # Use advanced Gemini analysis
    analysis = tutor.curriculum.get_advanced_analysis(question_data, user_answer, conversation_context)
    
    is_correct = analysis['is_correct']
    sentiment = analysis['sentiment']
    understanding_level = analysis['understanding_level']
    personalized_feedback = analysis['personalized_feedback']
    subject_insights = analysis.get('subject_specific_insights', '')
    learning_gap = analysis.get('learning_gap', '')
    misconceptions = analysis.get('specific_misconceptions', [])
    
    # Store user response
    st.session_state.conversation_history.append({
        'type': 'user',
        'content': f"**My answer:** {user_answer}"
    })
    
    # Update subject progress
    subject_stats = st.session_state.user_state['subject_progress'][current_subject]
    subject_stats['questions_answered'] += 1
    if is_correct:
        subject_stats['correct_answers'] += 1
    subject_stats['last_activity'] = time.time()
    
    # Update performance metrics and adapt difficulty
    new_difficulty = tutor.update_difficulty_based_on_performance(
        is_correct, response_time, current_difficulty
    )
    
    # Store response time for trend analysis
    st.session_state.user_state['response_times'].append({
        'timestamp': time.time(),
        'time_seconds': response_time,
        'difficulty': current_difficulty,
        'is_correct': is_correct
    })
    
    if is_correct:
        # For correct answers - acknowledge and challenge
        time_comment = ""
        if response_time < tutor.get_expected_time(current_difficulty) * 0.3:
            time_comment = " ⚡ That was quick thinking!"
        elif response_time > tutor.get_expected_time(current_difficulty) * 1.2:
            time_comment = " 💭 Good careful thinking!"
        
        feedback = f"✅ **Excellent!** {personalized_feedback}{time_comment}"
        st.session_state.user_state['total_correct'] += 1
        
        st.session_state.conversation_history.append({
            'type': 'tutor',
            'content': feedback
        })
        
    else:
        # For WRONG answers - COMPREHENSIVE EXPLANATION
        st.session_state.user_state['total_wrong'] += 1
        
        # Step 1: Immediate feedback with growth mindset
        initial_feedback = f"❌ **Learning Opportunity!**\n\nThe correct answer is **{question_data['answer']}**."
        st.session_state.conversation_history.append({
            'type': 'tutor',
            'content': initial_feedback
        })
        
        # Step 2: Generate and display comprehensive explanation
        try:
            comprehensive_explanation = tutor.curriculum.gemini_tutor.generate_comprehensive_explanation(
                question_data, user_answer, current_subject
            )
            
            # Split long explanations into multiple messages for better readability
            explanation_parts = split_long_message(comprehensive_explanation, max_length=600)
            for part in explanation_parts:
                st.session_state.conversation_history.append({
                    'type': 'tutor',
                    'content': part
                })
                
        except Exception as e:
            print(f"Error generating comprehensive explanation: {e}")
            # Fallback explanation
            fallback_explanation = generate_fallback_explanation(question_data, user_answer, current_subject, learning_gap)
            st.session_state.conversation_history.append({
                'type': 'tutor',
                'content': fallback_explanation
            })
        
        # Step 3: Address specific misconceptions if any
        if misconceptions:
            misconception_message = f"🔍 **Common misunderstandings to watch for:**\n\n" + "\n".join([f"• {misconception}" for misconception in misconceptions])
            st.session_state.conversation_history.append({
                'type': 'tutor',
                'content': misconception_message
            })
        
        # Step 4: Provide practice recommendation
        practice_tip = generate_practice_recommendation(current_subject, question_data.get('topic'), learning_gap)
        st.session_state.conversation_history.append({
            'type': 'tutor',
            'content': practice_tip
        })
    
    # Add subject-specific insights for both correct and incorrect answers
    if subject_insights:
        st.session_state.conversation_history.append({
            'type': 'tutor',
            'content': f"📊 **{current_subject.title()} Insight**: {subject_insights}"
        })
    
    # RL learning update
    current_state = st.session_state.user_state.copy()
    action = 'ask_' + current_difficulty + '_question'
    
    # Enhanced reward calculation
    base_reward = 15 if is_correct else -8
    time_bonus = 0
    
    # Reward efficient correct answers, penalize slow incorrect answers
    expected_time = tutor.get_expected_time(current_difficulty)
    if is_correct and response_time < expected_time * 0.5:
        time_bonus = 3  # Bonus for quick correct answers
    elif not is_correct and response_time > expected_time * 1.5:
        base_reward -= 2  # Penalty for slow incorrect answers
    
    user_response = {'is_correct': is_correct, 'sentiment': sentiment}
    is_confused = understanding_level in ["low", "medium"]
    reward = tutor.get_reward(user_response, action, is_confused) + time_bonus
    
    tutor.update_q_value(current_state, action, reward, st.session_state.user_state)
    
    # Record learning path with performance data
    st.session_state.user_state['learning_path'].append({
        'timestamp': time.time(),
        'subject': current_subject,
        'question': question_data['question'],
        'user_answer': user_answer,
        'is_correct': is_correct,
        'difficulty': current_difficulty,
        'topic': question_data.get('topic', 'general'),
        'response_time': response_time,
        'performance_score': st.session_state.user_state['performance_score'],
        'learning_gap': learning_gap if not is_correct else None
    })
    
    # Clear current question
    st.session_state.current_question = None
    st.rerun()

def split_long_message(message, max_length=800):
    """Split long messages into smaller parts for better readability"""
    if len(message) <= max_length:
        return [message]
    
    parts = []
    sentences = message.split('. ')
    current_part = ""
    
    for sentence in sentences:
        if len(current_part + sentence) < max_length:
            current_part += sentence + ". "
        else:
            if current_part:
                parts.append(current_part.strip())
            current_part = sentence + ". "
    
    if current_part:
        parts.append(current_part.strip())
    
    return parts

def generate_practice_recommendation(subject, topic, learning_gap):
    """Generate specific practice recommendations based on the learning gap"""
    practice_tips = {
        'mathematics': {
            'addition': "🔢 **Practice Tip**: Try practicing with number bonds and mental math exercises to build addition fluency.",
            'subtraction': "🔢 **Practice Tip**: Work on regrouping and borrowing with visual aids like base-ten blocks.",
            'multiplication': "🔢 **Practice Tip**: Practice times tables regularly and use arrays to visualize multiplication.",
            'division': "🔢 **Practice Tip**: Understand division as repeated subtraction and practice with remainders.",
            'default': "🔢 **Practice Tip**: Try similar problems with gradually increasing difficulty to build confidence."
        },
        'science': {
            'default': "🔬 **Practice Tip**: Review the scientific concepts and try relating them to real-world examples."
        },
        'history': {
            'default': "📜 **Practice Tip**: Create timelines or mind maps to better understand historical connections."
        },
        'geography': {
            'default': "🌍 **Practice Tip**: Use maps and visual aids to strengthen your geographical knowledge."
        },
        'english': {
            'default': "📖 **Practice Tip**: Practice with similar reading passages or writing exercises to improve."
        },
        'computer_science': {
            'default': "💻 **Practice Tip**: Break down problems into smaller steps and practice algorithmic thinking."
        }
    }
    
    subject_tips = practice_tips.get(subject, practice_tips['mathematics'])
    return subject_tips.get(topic, subject_tips['default'])

def generate_fallback_explanation(question, student_answer, subject, learning_gap):
    """Fallback explanation when Gemini fails"""
    return f"""
🤔 **Let me help you understand this {subject} concept better!**

**Your answer:** "{student_answer}"
**Correct answer:** {question['answer']}

**Where things went wrong:**
It looks like there was a misunderstanding in {learning_gap or 'your approach'}. Let me break this down step by step.

**Step-by-Step Solution:**
1. First, understand what the question is asking: {question['question']}
2. The key concept here is: {question.get('topic', 'this topic')}
3. The correct approach involves: {question.get('explanation', 'applying the right method')}

**Remember this tip:** 
Take your time with each step and double-check your work. Practice makes perfect!

🌟 **You're making great progress!** Every mistake is a learning opportunity. Let's try another one!
"""

def provide_hint(tutor):
    if st.session_state.current_question:
        question_data = st.session_state.current_question
        current_subject = st.session_state.user_state['current_subject']
        hint_message = f"💡 **{current_subject.title()} Hint for '{question_data['question']}':** Think about the key concepts and approach it systematically."
        st.session_state.conversation_history.append({
            'type': 'tutor',
            'content': hint_message
        })
        st.session_state.user_state['confusion_count'] = min(st.session_state.user_state.get('confusion_count', 0) + 1, 3)
        st.rerun()

def express_confusion(tutor):
    current_subject = st.session_state.user_state['current_subject']
    confusion_message = f"🤔 **I see you're confused with this {current_subject} concept.** Let me explain it more clearly..."
    
    st.session_state.conversation_history.append({
        'type': 'tutor', 
        'content': confusion_message
    })
    st.session_state.user_state['confusion_count'] = min(st.session_state.user_state.get('confusion_count', 0) + 2, 3)
    st.rerun()

def skip_question(tutor):
    if st.session_state.current_question:
        current_subject = st.session_state.user_state['current_subject']
        skip_message = f"↻ **{current_subject.title()} question skipped.** Let's try a different one!"
        st.session_state.conversation_history.append({
            'type': 'tutor',
            'content': skip_message
        })
        st.session_state.current_question = None
        st.session_state.user_state['confusion_count'] = min(st.session_state.user_state.get('confusion_count', 0) + 1, 3)
        st.rerun()

def main():
    st.title("🎓 Multi-Subject AI Tutor - RL + NLP + Gemini")
    st.markdown("""
    This intelligent tutor uses **Reinforcement Learning**, **Natural Language Processing**, and **Google Gemini AI** 
    to provide personalized learning across multiple subjects. Choose your subject and watch the AI adapt to your learning style!
    """)
    
    tutor = StreamlitTutor()
    
    # Sidebar for statistics and controls
    with st.sidebar:
        st.header("🎯 Learning Controls")
        
        # Subject Selection
        st.subheader("📚 Choose Subject")
        selected_subject = st.selectbox(
            "Select your learning subject:",
            options=st.session_state.available_subjects,
            index=st.session_state.available_subjects.index(st.session_state.user_state['current_subject'])
        )
        
        if selected_subject != st.session_state.user_state['current_subject']:
            if st.button("🔄 Switch Subject", use_container_width=True):
                st.session_state.user_state['current_subject'] = selected_subject
                st.session_state.current_question = None
                st.session_state.conversation_history.append({
                    'type': 'tutor',
                    'content': f"🔁 **Switched to {selected_subject.title()}!** Let's explore this subject together!"
                })
                st.rerun()
        
        # Difficulty selector
        st.subheader("🎯 Difficulty Mode")
        difficulty_mode = st.radio(
            "Select difficulty mode:",
            ["Adaptive (AI Recommended)", "Easy", "Medium", "Hard"],
            index=0,
            horizontal=False
        )
        
        # Map to internal values
        difficulty_map = {
            "Adaptive (AI Recommended)": "adaptive",
            "Easy": "easy", 
            "Medium": "medium",
            "Hard": "hard"
        }
        st.session_state.current_difficulty_setting = difficulty_map[difficulty_mode]
        
        # Control buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Reset Session", use_container_width=True):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                tutor.initialize_session_state()
                st.rerun()
        
        with col2:
            if st.button("📊 Show Analytics", use_container_width=True):
                st.session_state.show_analytics = not st.session_state.get('show_analytics', False)
                st.rerun()
        
        st.header("📊 Your Learning Stats")
        
        # Current subject stats
        current_subject = st.session_state.user_state['current_subject']
        subject_stats = st.session_state.user_state['subject_progress'][current_subject]
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Questions", st.session_state.user_state['questions_answered'])
            st.metric("Correct", st.session_state.user_state['total_correct'])
        with col2:
            st.metric("Wrong", st.session_state.user_state['total_wrong'])
            
            accuracy = 0
            if st.session_state.user_state['questions_answered'] > 0:
                accuracy = (st.session_state.user_state['total_correct'] / 
                           st.session_state.user_state['questions_answered']) * 100
            st.metric("Accuracy", f"{accuracy:.1f}%")
        
        # Safe progress calculation for accuracy
        accuracy_progress = max(0.0, min(accuracy / 100, 1.0))
        st.progress(accuracy_progress)
        
        # Subject-specific accuracy
        subject_accuracy = 0
        if subject_stats['questions_answered'] > 0:
            subject_accuracy = (subject_stats['correct_answers'] / subject_stats['questions_answered']) * 100
        st.metric(f"{current_subject.title()} Accuracy", f"{subject_accuracy:.1f}%")
        
        # Performance Analytics
        st.header("📈 Performance Analytics")
        
        # Current performance level
        performance = st.session_state.user_state.get('performance_score', 0.5)
        performance_level = "🚀 Advanced" if performance > 0.7 else "🎯 Proficient" if performance > 0.5 else "🌱 Developing"
        st.metric("Learning Level", performance_level)
        
        # Average response time
        response_times = st.session_state.user_state.get('response_times', [])
        if response_times:
            recent_times = [rt['time_seconds'] for rt in response_times[-5:]]
            avg_time = sum(recent_times) / len(recent_times) if recent_times else 0
            st.metric("Avg Response Time", f"{avg_time:.1f}s")
        
        # Current difficulty
        current_diff = st.session_state.user_state.get('current_difficulty', 'medium')
        st.metric("Current Difficulty", current_diff.title())
        
        # Performance trend
        if len(response_times) > 1:
            recent_correct = sum(1 for rt in response_times[-5:] if rt['is_correct'])
            st.metric("Recent Accuracy", f"{recent_correct}/5")
        
        # Session duration
        session_duration = time.time() - st.session_state.user_state['session_start']
        st.metric("Session Time", f"{int(session_duration // 60)}m {int(session_duration % 60)}s")
        
        st.header("🤖 AI Learning Stats")
        st.metric("Learned States", len(st.session_state.q_table))
        st.metric("Learning Steps", len(st.session_state.learning_history))
        
        # Show current state with description
        current_state = tutor.get_state_representation(st.session_state.user_state)
        state_descriptions = {
            'c0_w0_cf0': "🆕 New Session",
            'c1_w0_cf0': "👍 Good Start", 
            'c2_w0_cf0': "🔥 On Fire!",
            'c3_w0_cf0': "🎯 Excellent!",
            'c0_w1_cf0': "⚠️  Minor Struggle",
            'c0_w2_cf0': "🚨 Needs Help", 
            'c0_w3_cf0': "🆘 Major Difficulty",
            'c0_w0_cf1': "🤔 Slightly Confused",
            'c0_w0_cf2': "😵 Very Confused"
        }
        
        # Extract base state without subject
        base_state = '_'.join(current_state.split('_')[:3])
        state_desc = state_descriptions.get(base_state, "📊 Learning...")
        st.metric("Current State", f"{current_state}\n{state_desc}")
        
        # Last action taken
        if st.session_state.get('last_action'):
            last_action = st.session_state.last_action.replace('_', ' ').title()
            st.metric("Last AI Action", last_action)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header(f"💬 {st.session_state.user_state['current_subject'].title()} Learning Session")
        
        # Tutorial expander
        with st.expander("🎓 How to use this Multi-Subject Tutor", expanded=st.session_state.get('show_tutorial', True)):
            st.markdown(f"""
            ### Welcome to Your AI Tutor!
            
            1. **Choose Subject**: Select from {len(st.session_state.available_subjects)} subjects in the sidebar
            2. **Set Difficulty**: Adaptive (recommended), Easy, Medium, or Hard
            3. **Start Learning**: Click 'Start New Question' to begin
            4. **Get Help**: Use buttons for hints or express confusion
            5. **Watch AI Learn**: The tutor adapts based on your performance
            
            **Available Subjects**: {', '.join([s.title() for s in st.session_state.available_subjects])}
            
            **AI Features**:
            - 🤖 Reinforcement Learning that adapts difficulty in real-time
            - 💬 Gemini AI for intelligent question generation and explanations
            - 🎯 Performance-based challenge adjustment
            - 📈 Comprehensive learning analytics
            - 🌟 Growth-focused feedback system
            """)
            if st.button("Got it! Start Learning"):
                st.session_state.show_tutorial = False
                st.session_state.subject_selected = True
                st.rerun()
        
        # Display conversation history
        st.subheader("Conversation History")
        chat_container = st.container()
        
        with chat_container:
            for msg in st.session_state.conversation_history[-15:]:
                if msg['type'] == 'tutor':
                    with st.chat_message("assistant"):
                        st.write(msg['content'])
                else:
                    with st.chat_message("user"):
                        st.write(msg['content'])
        
        # Current question or action section
        st.subheader("📝 Current Activity")
        
        if st.session_state.current_question:
            question_data = st.session_state.current_question
            st.info(f"**{question_data.get('subject', 'General').title()} Question:** {question_data['question']}")
            st.caption(f"Difficulty: {question_data['difficulty'].title()} | Topic: {question_data.get('topic', 'General')}")

            # Answer input
            user_answer = st.chat_input("Type your answer here...")
            
            if user_answer:
                process_answer(tutor, user_answer)
            
            # Action buttons
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("💡 Get Hint", use_container_width=True, help="Get a helpful hint"):
                    provide_hint(tutor)
            with col2:
                if st.button("❓ I'm Confused", use_container_width=True, help="Express confusion about the concept"):
                    express_confusion(tutor)
            with col3:
                if st.button("↻ Skip Question", use_container_width=True, help="Skip to next question"):
                    skip_question(tutor)
        else:
            # Start new interaction
            if not st.session_state.subject_selected:
                st.info("👆 Select a subject and click 'Got it! Start Learning' to begin!")
            else:
                st.info(f"Ready to learn {st.session_state.user_state['current_subject'].title()}! Start a new question to begin.")
                if st.button("🎯 Start New Question", use_container_width=True, type="primary"):
                    start_new_question(tutor)
    
    with col2:
        st.header("🧠 AI Strategy Dashboard")
        
        # Subject progress overview
        st.subheader("📚 Subject Progress")
        for subject, stats in st.session_state.user_state['subject_progress'].items():
            if stats['questions_answered'] > 0:
                accuracy = (stats['correct_answers'] / stats['questions_answered']) * 100
                emoji = "🎯" if accuracy > 80 else "📚" if accuracy > 60 else "🌱"
                st.write(f"{emoji} **{subject.title()}**: {stats['questions_answered']} questions, {accuracy:.0f}% accuracy")
        
        # Real-time learning visualization
        st.subheader("📈 Learning Progress")
        
        if st.session_state.learning_history:
            recent_rewards = [step['reward'] for step in st.session_state.learning_history[-10:]]
            if recent_rewards:
                avg_reward = sum(recent_rewards) / len(recent_rewards)
                st.metric("Recent Avg Reward", f"{avg_reward:.1f}")
            
            # Subject-specific learning
            current_subject_steps = [step for step in st.session_state.learning_history[-5:] 
                                   if step.get('subject') == st.session_state.user_state['current_subject']]
            if current_subject_steps:
                positive_steps = sum(1 for step in current_subject_steps if step['reward'] > 0)
                st.metric(f"Recent {st.session_state.user_state['current_subject'].title()} Success", f"{positive_steps}/{len(current_subject_steps)}")
        
        # Show what the AI is learning
        st.subheader("🎯 Learned Teaching Strategies")
        
        learned_strategies = []
        for state, actions in st.session_state.q_table.items():
            if actions:
                best_action = max(actions.items(), key=lambda x: x[1])
                # Only show strategies for current subject
                if st.session_state.user_state['current_subject'][:3] in state:
                    action_name = best_action[0].replace('_', ' ').title()
                    confidence = best_action[1]
                    learned_strategies.append({
                        'state': state,
                        'strategy': action_name,
                        'confidence': confidence
                    })
        
        if learned_strategies:
            # Sort by confidence (absolute value for negative cases)
            learned_strategies.sort(key=lambda x: abs(x['confidence']), reverse=True)
            
            for strategy in learned_strategies[:6]:
                # Display strategy
                st.write(f"**{strategy['state']}** → {strategy['strategy']}")
                
                # Safe progress calculation
                confidence = strategy['confidence']
                
                # Handle both positive and negative Q-values
                if confidence > 0:
                    progress_value = min(confidence / 100, 1.0)
                    st.progress(max(0.0, progress_value))
                    st.caption(f"Q-value: {confidence:.1f}")
                else:
                    st.progress(0.1)
                    st.caption(f"Q-value: {confidence:.1f} (Learning)")
        else:
            st.info("🤖 AI is exploring teaching strategies...")
        
        # Technical details
        with st.expander("🔬 Technical Details"):
            st.markdown("""
            **Multi-Subject Reinforcement Learning**:
            - State: (correct_streak, wrong_streak, confusion_level, subject, performance, difficulty)
            - Actions: Ask questions, give hints, explain concepts, encourage
            - Reward system adapts to subject context and performance
            
            **Adaptive Difficulty System**:
            - Increases difficulty after 3+ consecutive correct answers
            - Decreases difficulty after 2+ consecutive wrong answers  
            - Considers response time and performance scores
            - Provides smooth transitions with explanations
            
            **Gemini AI Integration**:
            - Dynamic question generation for 6+ subjects
            - Advanced response analysis per subject
            - Comprehensive explanations for wrong answers
            - Cross-subject knowledge transfer
            """)

if __name__ == "__main__":
    main()