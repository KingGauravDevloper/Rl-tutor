import random
import json
import time
from src.gemini_integration import GeminiTutor
from src.nlp_processor import SimpleNLP

class CurriculumManager:
    def __init__(self, curriculum_file='data/math_curriculum.json', use_gemini=True):
        self.curriculum_file = curriculum_file
        self.use_gemini = use_gemini
        self.current_subject = 'mathematics'
        self.previous_questions = []
        self.max_question_history = 10
        
        # Always load curriculum as fallback
        self.load_curriculum()
        
        if self.use_gemini:
            try:
                self.gemini_tutor = GeminiTutor()
                print("✅ Gemini AI integration enabled")
                # Check available methods on GeminiTutor
                self.gemini_methods = dir(self.gemini_tutor)
                print(f"Available Gemini methods: {[m for m in self.gemini_methods if not m.startswith('_')]}")
                
                # Try to get available subjects, fallback if not available
                if hasattr(self.gemini_tutor, 'get_available_subjects'):
                    self.available_subjects = self.gemini_tutor.get_available_subjects()
                else:
                    self.available_subjects = ['mathematics', 'science', 'history', 'geography', 'english', 'computer_science']
            except Exception as e:
                print(f"⚠️  Gemini disabled: {e}")
                self.use_gemini = False
        else:
            print("ℹ️  Gemini AI disabled, using curriculum file only")
            self.available_subjects = self.get_available_subjects_from_curriculum()
    
    def load_curriculum(self):
        """Load curriculum from file"""
        try:
            with open(self.curriculum_file, 'r') as f:
                self.curriculum = json.load(f)
            print(f"✅ Loaded curriculum with {len(self.curriculum['topics'])} topics")
        except FileNotFoundError:
            print("⚠️  Curriculum file not found, creating comprehensive fallback curriculum")
            self.curriculum = self.create_fallback_curriculum()
        except Exception as e:
            print(f"⚠️  Error loading curriculum: {e}")
            self.curriculum = self.create_fallback_curriculum()
    
    def create_fallback_curriculum(self):
        """Create a comprehensive fallback curriculum"""
        return {
            "topics": [
                {
                    "id": "mathematics_basic",
                    "name": "Basic Mathematics",
                    "questions": [
                        {"question": "What is 2 + 3?", "answer": "5", "difficulty": "easy", "subject": "mathematics", "topic": "addition"},
                        {"question": "What is 7 + 8?", "answer": "15", "difficulty": "easy", "subject": "mathematics", "topic": "addition"},
                        {"question": "What is 10 - 4?", "answer": "6", "difficulty": "easy", "subject": "mathematics", "topic": "subtraction"},
                        {"question": "What is 5 × 6?", "answer": "30", "difficulty": "medium", "subject": "mathematics", "topic": "multiplication"},
                        {"question": "What is 20 ÷ 4?", "answer": "5", "difficulty": "medium", "subject": "mathematics", "topic": "division"},
                        {"question": "What is 3² + 4²?", "answer": "25", "difficulty": "hard", "subject": "mathematics", "topic": "exponents"}
                    ]
                },
                {
                    "id": "science_basic",
                    "name": "Basic Science",
                    "questions": [
                        {"question": "What planet is known as the Red Planet?", "answer": "Mars", "difficulty": "easy", "subject": "science", "topic": "astronomy"},
                        {"question": "What is H₂O commonly known as?", "answer": "Water", "difficulty": "easy", "subject": "science", "topic": "chemistry"},
                        {"question": "What force pulls objects toward Earth?", "answer": "Gravity", "difficulty": "medium", "subject": "science", "topic": "physics"}
                    ]
                },
                {
                    "id": "history_basic",
                    "name": "Basic History",
                    "questions": [
                        {"question": "Who was the first president of the United States?", "answer": "George Washington", "difficulty": "easy", "subject": "history", "topic": "us_history"},
                        {"question": "In what year did World War II end?", "answer": "1945", "difficulty": "medium", "subject": "history", "topic": "world_history"}
                    ]
                }
            ]
        }
    
    def get_question(self, difficulty=None, topic=None, subject=None, student_level=None):
        """Get a unique question for the specified subject"""
        if subject:
            self.set_subject(subject)
        
        # Try Gemini first if enabled and method exists
        if self.use_gemini and hasattr(self.gemini_tutor, 'generate_question'):
            try:
                level_desc = self.get_student_level_description(student_level)
                
                question = self.gemini_tutor.generate_question(
                    subject=self.current_subject, 
                    difficulty=difficulty,
                    specific_topic=topic,
                    previous_questions=self.previous_questions,
                    student_level=level_desc
                )
                
                if question and 'question' in question:
                    # Store the full question object for better tracking
                    self.previous_questions.append(question)
                    if len(self.previous_questions) > self.max_question_history:
                        self.previous_questions.pop(0)
                
                print(f"🎯 Gemini generated {self.current_subject} question: {question['question'][:50]}...")
                return question
            except Exception as e:
                print(f"⚠️  Gemini question generation failed: {e}")
                # Fall through to curriculum questions
        
        # Use curriculum questions
        return self.get_question_from_curriculum(difficulty, topic)
    
    def get_question_from_curriculum(self, difficulty=None, topic=None):
        """Get question from curriculum with rotation and filtering"""
        questions = []
        for topic_data in self.curriculum.get('topics', []):
            for q in topic_data.get('questions', []):
                if q.get('subject', 'mathematics') == self.current_subject:
                    questions.append(q)
        
        if difficulty:
            questions = [q for q in questions if q.get('difficulty') == difficulty]
        
        if topic:
            questions = [q for q in questions if q.get('topic') == topic]
        
        # Avoid repetition
        if questions and self.previous_questions:
            available_questions = [q for q in questions if q['question'] not in [pq.get('question', '') for pq in self.previous_questions if isinstance(pq, dict)]]
            if available_questions:
                question = random.choice(available_questions)
            else:
                question = random.choice(questions)
        else:
            question = random.choice(questions) if questions else None
        
        # Add to history
        if question:
            self.previous_questions.append(question)
            if len(self.previous_questions) > self.max_question_history:
                self.previous_questions.pop(0)
        
        if question:
            print(f"📚 Curriculum {self.current_subject} question: {question['question'][:50]}...")
        
        return question
    
    def get_student_level_description(self, student_level):
        """Convert performance score to descriptive level"""
        if not student_level:
            return "beginner"
        
        if student_level > 0.8:
            return "advanced"
        elif student_level > 0.6:
            return "intermediate"
        elif student_level > 0.4:
            return "beginner"
        else:
            return "needs support"
    
    def set_subject(self, subject):
        """Set the current learning subject"""
        if subject in self.get_available_subjects():
            self.current_subject = subject
            print(f"✅ Subject changed to: {subject}")
            return True
        else:
            print(f"⚠️  Subject {subject} not available, keeping current: {self.current_subject}")
            return False
    
    def get_available_subjects(self):
        """Get list of available subjects"""
        if self.use_gemini and hasattr(self, 'available_subjects'):
            return self.available_subjects
        else:
            return self.get_available_subjects_from_curriculum()
    
    def get_available_subjects_from_curriculum(self):
        """Extract subjects from curriculum"""
        subjects = set()
        for topic_data in self.curriculum.get('topics', []):
            for q in topic_data.get('questions', []):
                subjects.add(q.get('subject', 'mathematics'))
        return list(subjects) if subjects else ['mathematics']
    
    def get_subject_topics(self, subject=None, difficulty=None):
        """Get topics for a subject"""
        if subject is None:
            subject = self.current_subject
        
        if self.use_gemini and hasattr(self.gemini_tutor, 'get_subject_topics'):
            try:
                return self.gemini_tutor.get_subject_topics(subject, difficulty)
            except Exception as e:
                print(f"⚠️  Gemini topic retrieval failed: {e}")
        
        # Extract topics from curriculum
        topics = set()
        for topic_data in self.curriculum.get('topics', []):
            for q in topic_data.get('questions', []):
                if q.get('subject', 'mathematics') == subject:
                    if not difficulty or q.get('difficulty') == difficulty:
                        topics.add(q.get('topic', 'general'))
        return list(topics) if topics else ['general']
    
    def check_answer(self, question, user_answer):
        """Check answer using available methods"""
        if self.use_gemini and hasattr(self.gemini_tutor, 'analyze_student_response'):
            try:
                analysis = self.gemini_tutor.analyze_student_response(
                    question, user_answer, subject=self.current_subject
                )
                return analysis.get('is_correct', False)
            except Exception as e:
                print(f"⚠️  Gemini analysis failed: {e}")
        
        # Fallback to simple checking
        correct_answer = question.get('answer', '')
        return str(user_answer).strip().lower() == str(correct_answer).lower()
    
    def get_advanced_analysis(self, question, user_answer, conversation_context=""):
        """Get advanced analysis using available methods"""
        if self.use_gemini and hasattr(self.gemini_tutor, 'analyze_student_response'):
            try:
                return self.gemini_tutor.analyze_student_response(
                    question, user_answer, conversation_context, self.current_subject
                )
            except Exception as e:
                print(f"⚠️  Gemini advanced analysis failed: {e}")
        
        # Fallback to curriculum-based analysis
        return self.get_fallback_analysis(question, user_answer)
    
    def get_fallback_analysis(self, question, user_answer):
        """Provide fallback analysis when Gemini is not available"""
        is_correct = self.check_answer(question, user_answer)
        
        # Simple NLP analysis
        try:
            nlp = SimpleNLP()
            sentiment = nlp.analyze_sentiment(user_answer)
        except:
            sentiment = "neutral"
        
        # Generate contextual feedback
        subject = question.get('subject', 'mathematics')
        topic = question.get('topic', 'general')
        
        if is_correct:
            feedback = f"Excellent work! You correctly answered this {subject} question about {topic}."
            understanding = "high"
        else:
            correct_answer = question.get('answer', 'the correct answer')
            feedback = f"Good attempt! The correct answer was '{correct_answer}'. This {subject} concept about {topic} needs more practice."
            understanding = "medium"
        
        return {
            "is_correct": is_correct,
            "sentiment": sentiment,
            "confidence_score": 0.7 if is_correct else 0.3,
            "understanding_level": understanding,
            "specific_misconceptions": [],
            "personalized_feedback": feedback,
            "suggested_next_steps": f"practice more {topic} problems in {subject}",
            "subject_specific_insights": f"showing progress in {subject}",
            "learning_gap": topic if not is_correct else None
        }