import google.generativeai as genai
import os
from dotenv import load_dotenv
import json
import random

load_dotenv()

class GeminiTutor:
    def __init__(self):
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-pro')
        
        # Expanded subjects with detailed topics
        self.subjects = {
            'mathematics': {
                'easy': ['basic addition', 'single-digit subtraction', 'counting', 'shapes', 'simple patterns'],
                'medium': ['multiplication', 'division', 'fractions', 'word problems', 'geometry basics'],
                'hard': ['algebra', 'percentages', 'ratios', 'advanced word problems', 'basic equations']
            },
            'science': {
                'easy': ['animal classification', 'plant parts', 'weather', 'simple machines', 'solar system'],
                'medium': ['human body', 'ecosystems', 'states of matter', 'electricity', 'magnetism'],
                'hard': ['physics concepts', 'chemistry basics', 'biology systems', 'earth science', 'scientific method']
            },
            'history': {
                'easy': ['famous leaders', 'important dates', 'ancient civilizations', 'explorers', 'inventions'],
                'medium': ['world wars', 'government systems', 'economic concepts', 'cultural movements', 'historical figures'],
                'hard': ['political theories', 'historical analysis', 'cause and effect', 'primary sources', 'historical impact']
            },
            'geography': {
                'easy': ['continents', 'oceans', 'countries', 'capitals', 'landforms'],
                'medium': ['climate zones', 'population distribution', 'economic geography', 'cultural regions', 'map skills'],
                'hard': ['geopolitics', 'environmental issues', 'urban planning', 'globalization', 'geographic data analysis']
            },
            'english': {
                'easy': ['vocabulary', 'simple grammar', 'reading comprehension', 'spelling', 'basic writing'],
                'medium': ['sentence structure', 'paragraph writing', 'literary devices', 'poetry', 'story elements'],
                'hard': ['essay writing', 'literary analysis', 'critical thinking', 'rhetorical devices', 'advanced comprehension']
            },
            'computer_science': {
                'easy': ['basic algorithms', 'computer parts', 'simple coding concepts', 'digital literacy', 'internet basics'],
                'medium': ['programming logic', 'data structures', 'web development', 'cybersecurity basics', 'software development'],
                'hard': ['advanced algorithms', 'system design', 'machine learning concepts', 'database design', 'networking']
            }
        }
    
    def get_available_subjects(self):
        """Return list of available subjects"""
        return list(self.subjects.keys())

    def generate_question(self, subject='mathematics', difficulty='easy', specific_topic=None, previous_questions=None, student_level=None):
        """Generate a unique question using Gemini with context"""
        if subject not in self.subjects:
            subject = 'mathematics'  # Default fallback
        
        if specific_topic is None:
            # Choose a random topic for the subject and difficulty
            available_topics = self.subjects[subject].get(difficulty, [])
            if available_topics:
                topic = random.choice(available_topics)
            else:
                topic = random.choice(self.subjects[subject]['easy'])  # Fallback to easy topics
        else:
            topic = specific_topic
        
        # Build context to avoid repetition - use question content, not just question objects
        context_info = ""
        if previous_questions:
            # Extract just the question text from the previous questions
            recent_question_texts = []
            for q in previous_questions[-5:]:  # Check last 5 questions
                if isinstance(q, dict) and 'question' in q:
                    recent_question_texts.append(q['question'])
                elif isinstance(q, str):
                    recent_question_texts.append(q)
            
            if recent_question_texts:
                # Show only first 2 to avoid token limits
                context_info = f"CRITICAL: Avoid questions similar to these recent ones: {', '.join(recent_question_texts[:2])}"
        
        if student_level:
            context_info += f" The student is at {student_level} level."
        
        # Add stronger emphasis on uniqueness
        uniqueness_prompt = """
        IMPORTANT: This question MUST be completely different from any recent questions.
        Be creative and generate something unique that tests the same concept in a fresh way.
        """
        
        prompt = f"""
        Generate a unique {difficulty} difficulty {subject} question about {topic} for students.
        {context_info}
        
        {uniqueness_prompt}
        
        The question should be:
        - Clear and educational
        - Test understanding of the {subject} concept
        - Completely different from typical textbook questions
        - Require some thinking (not too obvious)
        - Appropriate for {difficulty} level in {subject}
        - Creative and engaging
        
        Return ONLY a JSON object with this exact structure:
        {{
            "question": "the {subject} question here",
            "answer": "the correct answer here",
            "difficulty": "{difficulty}",
            "topic": "{topic}",
            "subject": "{subject}",
            "explanation": "brief explanation of how to solve it",
            "question_type": "multiple_choice/open_ended/true_false"
        }}
        
        Make this question truly unique and different from common examples!
        """
        
        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Extract JSON from response
            if '```json' in response_text:
                response_text = response_text.split('```json')[1].split('```')[0]
            elif '```' in response_text:
                response_text = response_text.split('```')[1]
            
            question_data = json.loads(response_text)
            # Ensure subject is set correctly
            question_data['subject'] = subject
            
            # Check if this question is too similar to previous ones
            if previous_questions:
                new_question = question_data['question'].lower()
                for prev_q in previous_questions[-5:]:
                    if isinstance(prev_q, dict) and 'question' in prev_q:
                        prev_question = prev_q['question'].lower()
                        # Simple similarity check
                        if new_question == prev_question:
                            print("⚠️  Generated duplicate question, trying again...")
                            return self.get_varied_fallback_question(subject, difficulty, topic, previous_questions)
            
            return question_data
            
        except Exception as e:
            print(f"Error generating {subject} question: {e}")
            # Fallback with more varied questions
            return self.get_varied_fallback_question(subject, difficulty, topic, previous_questions)

    def get_varied_fallback_question(self, subject, difficulty, topic, previous_questions=None):
        """More varied fallback questions for different subjects with rotation"""
        fallback_sets = {
            'mathematics': {
                'easy': [
                    {
                        'question': 'If you have 8 apples and give 3 to your friend, how many do you have left?',
                        'answer': '5',
                        'difficulty': 'easy',
                        'topic': 'subtraction',
                        'subject': 'mathematics',
                        'explanation': '8 - 3 = 5 apples remaining',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is 15 - 7?',
                        'answer': '8', 
                        'difficulty': 'easy',
                        'topic': 'subtraction',
                        'subject': 'mathematics',
                        'explanation': '15 minus 7 equals 8',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'If a pizza has 6 slices and you eat 2, how many slices remain?',
                        'answer': '4',
                        'difficulty': 'easy',
                        'topic': 'subtraction',
                        'subject': 'mathematics',
                        'explanation': '6 - 2 = 4 slices left',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is 9 + 6?',
                        'answer': '15',
                        'difficulty': 'easy',
                        'topic': 'addition',
                        'subject': 'mathematics',
                        'explanation': '9 + 6 = 15',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is 4 × 3?',
                        'answer': '12',
                        'difficulty': 'easy',
                        'topic': 'multiplication',
                        'subject': 'mathematics',
                        'explanation': '4 times 3 equals 12',
                        'question_type': 'open_ended'
                    }
                ],
                'medium': [
                    {
                        'question': 'What is 7 × 8?',
                        'answer': '56',
                        'difficulty': 'medium',
                        'topic': 'multiplication',
                        'subject': 'mathematics',
                        'explanation': '7 times 8 equals 56',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'If you have 4 boxes with 6 cookies each, how many cookies total?',
                        'answer': '24',
                        'difficulty': 'medium', 
                        'topic': 'multiplication',
                        'subject': 'mathematics',
                        'explanation': '4 × 6 = 24 cookies',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is 72 ÷ 9?',
                        'answer': '8',
                        'difficulty': 'medium',
                        'topic': 'division',
                        'subject': 'mathematics',
                        'explanation': '72 divided by 9 equals 8',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is 45 ÷ 5?',
                        'answer': '9',
                        'difficulty': 'medium',
                        'topic': 'division',
                        'subject': 'mathematics',
                        'explanation': '45 divided by 5 equals 9',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is 1/2 + 1/4?',
                        'answer': '3/4',
                        'difficulty': 'medium',
                        'topic': 'fractions',
                        'subject': 'mathematics',
                        'explanation': '1/2 = 2/4, so 2/4 + 1/4 = 3/4',
                        'question_type': 'open_ended'
                    }
                ],
                'hard': [
                    {
                        'question': 'If a train travels at 60 mph for 2.5 hours, how far does it go?',
                        'answer': '150',
                        'difficulty': 'hard',
                        'topic': 'word problems',
                        'subject': 'mathematics',
                        'explanation': '60 × 2.5 = 150 miles',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is 25% of 200?',
                        'answer': '50',
                        'difficulty': 'hard',
                        'topic': 'percentages',
                        'subject': 'mathematics',
                        'explanation': '25% of 200 is 50 (200 × 0.25 = 50)',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'Solve for x: 3x + 7 = 22',
                        'answer': '5',
                        'difficulty': 'hard',
                        'topic': 'algebra',
                        'subject': 'mathematics',
                        'explanation': '3x = 15, so x = 5',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is 15% of 80?',
                        'answer': '12',
                        'difficulty': 'hard',
                        'topic': 'percentages',
                        'subject': 'mathematics',
                        'explanation': '15% of 80 is 12 (80 × 0.15 = 12)',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'A triangle has base 10 and height 8. What is its area?',
                        'answer': '40',
                        'difficulty': 'hard',
                        'topic': 'geometry',
                        'subject': 'mathematics',
                        'explanation': 'Area = 1/2 × base × height = 1/2 × 10 × 8 = 40',
                        'question_type': 'open_ended'
                    }
                ]
            },
            'science': {
                'easy': [
                    {
                        'question': 'What planet is known as the Red Planet?',
                        'answer': 'Mars',
                        'difficulty': 'easy',
                        'topic': 'astronomy',
                        'subject': 'science',
                        'explanation': 'Mars appears red due to iron oxide on its surface',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What gas do plants absorb from the air?',
                        'answer': 'Carbon dioxide',
                        'difficulty': 'easy',
                        'topic': 'biology',
                        'subject': 'science',
                        'explanation': 'Plants use carbon dioxide for photosynthesis',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is the closest star to Earth?',
                        'answer': 'The Sun',
                        'difficulty': 'easy',
                        'topic': 'astronomy',
                        'subject': 'science',
                        'explanation': 'The Sun is our closest star',
                        'question_type': 'open_ended'
                    }
                ],
                'medium': [
                    {
                        'question': 'What is the process by which plants make their own food?',
                        'answer': 'Photosynthesis',
                        'difficulty': 'medium',
                        'topic': 'biology',
                        'subject': 'science',
                        'explanation': 'Plants use sunlight to convert carbon dioxide and water into glucose',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What are the three states of matter?',
                        'answer': 'Solid, liquid, gas',
                        'difficulty': 'medium',
                        'topic': 'chemistry',
                        'subject': 'science',
                        'explanation': 'Matter exists in three fundamental states',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What force keeps planets in orbit around the sun?',
                        'answer': 'Gravity',
                        'difficulty': 'medium',
                        'topic': 'physics',
                        'subject': 'science',
                        'explanation': 'Gravitational force attracts planets to the sun',
                        'question_type': 'open_ended'
                    }
                ],
                'hard': [
                    {
                        'question': 'What is Newton\'s First Law of Motion?',
                        'answer': 'An object at rest stays at rest, an object in motion stays in motion',
                        'difficulty': 'hard',
                        'topic': 'physics',
                        'subject': 'science',
                        'explanation': 'Unless acted upon by an external force',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What is the chemical formula for water?',
                        'answer': 'H2O',
                        'difficulty': 'hard',
                        'topic': 'chemistry',
                        'subject': 'science',
                        'explanation': 'Water consists of two hydrogen atoms and one oxygen atom',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What organ pumps blood throughout the body?',
                        'answer': 'Heart',
                        'difficulty': 'hard',
                        'topic': 'biology',
                        'subject': 'science',
                        'explanation': 'The heart circulates blood through the circulatory system',
                        'question_type': 'open_ended'
                    }
                ]
            },
            'history': {
                'easy': [
                    {
                        'question': 'Who was the first president of the United States?',
                        'answer': 'George Washington',
                        'difficulty': 'easy',
                        'topic': 'us_history',
                        'subject': 'history',
                        'explanation': 'George Washington served from 1789 to 1797',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'In what year did World War II end?',
                        'answer': '1945',
                        'difficulty': 'easy',
                        'topic': 'world_history',
                        'subject': 'history',
                        'explanation': 'World War II ended in 1945',
                        'question_type': 'open_ended'
                    }
                ],
                'medium': [
                    {
                        'question': 'What ancient civilization built the pyramids?',
                        'answer': 'Ancient Egyptians',
                        'difficulty': 'medium',
                        'topic': 'ancient_history',
                        'subject': 'history',
                        'explanation': 'The Egyptians built the pyramids as tombs for pharaohs',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'Who wrote the Declaration of Independence?',
                        'answer': 'Thomas Jefferson',
                        'difficulty': 'medium',
                        'topic': 'us_history',
                        'subject': 'history',
                        'explanation': 'Thomas Jefferson was the primary author',
                        'question_type': 'open_ended'
                    }
                ],
                'hard': [
                    {
                        'question': 'What was the main cause of the Cold War?',
                        'answer': 'Ideological differences between capitalism and communism',
                        'difficulty': 'hard',
                        'topic': 'political_history',
                        'subject': 'history',
                        'explanation': 'Tensions between democratic Western nations and communist Eastern bloc',
                        'question_type': 'open_ended'
                    },
                    {
                        'question': 'What event started World War I?',
                        'answer': 'Assassination of Archduke Franz Ferdinand',
                        'difficulty': 'hard',
                        'topic': 'world_history',
                        'subject': 'history',
                        'explanation': 'His assassination in 1914 triggered the war',
                        'question_type': 'open_ended'
                    }
                ]
            }
        }
        
        # Get fallbacks for the subject, default to mathematics if subject not found
        subject_fallbacks = fallback_sets.get(subject, fallback_sets['mathematics'])
        difficulty_fallbacks = subject_fallbacks.get(difficulty, subject_fallbacks['easy'])
        
        # If we have previous questions, try to avoid repetition
        if previous_questions and difficulty_fallbacks:
            # Extract previous question texts
            prev_texts = []
            for q in previous_questions[-10:]:  # Check more questions
                if isinstance(q, dict) and 'question' in q:
                    prev_texts.append(q['question'].lower())
            
            # Find questions that haven't been asked recently
            available_questions = [q for q in difficulty_fallbacks if q['question'].lower() not in prev_texts]
            
            if available_questions:
                return random.choice(available_questions)
        
        # If all questions have been used or no previous questions, return random
        return random.choice(difficulty_fallbacks) if difficulty_fallbacks else None

    def generate_comprehensive_explanation(self, question, student_answer, subject="mathematics"):
        """
        Generate a comprehensive, teacher-like explanation when student answers incorrectly
        """
        prompt = f"""
        You are a patient, supportive {subject} teacher. A student just answered a question incorrectly, 
        and you need to provide a comprehensive explanation to help them understand.
        
        SUBJECT: {subject}
        ORIGINAL QUESTION: {question['question']}
        STUDENT'S WRONG ANSWER: "{student_answer}"
        CORRECT ANSWER: {question['answer']}
        TOPIC: {question.get('topic', 'general')}
        DIFFICULTY LEVEL: {question.get('difficulty', 'medium')}
        
        Please provide a COMPREHENSIVE teaching explanation with these sections:
        
        1. **Acknowledge and Encourage**: Start with positive reinforcement - acknowledge their effort
        2. **Identify the Mistake**: Clearly point out where they went wrong in their thinking
        3. **Step-by-Step Solution**: Break down the correct approach into clear, manageable steps
        4. **Concept Explanation**: Explain the underlying concept they need to understand
        5. **Common Pitfalls**: Mention common mistakes students make with this type of problem
        6. **Practice Tip**: Give one specific tip for how to approach similar problems
        7. **Confidence Boost**: End with encouragement and confidence building
        
        Make it feel like a real teacher patiently explaining to a student. Use analogies if helpful.
        Be specific about their particular wrong answer and address it directly.
        
        Format your response clearly with emojis and section breaks to make it engaging.
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"Error generating comprehensive explanation: {e}")
            return self.get_fallback_explanation(question, student_answer, subject)
    
    def get_fallback_explanation(self, question, student_answer, subject):
        """Fallback explanation if Gemini fails"""
        return f"""
🤔 **Let me help you understand this {subject} concept better!**

**Your answer:** "{student_answer}"
**Correct answer:** {question['answer']}

**Where things went wrong:**
It looks like there was a misunderstanding in your approach. Let me break this down step by step.

**Step-by-Step Solution:**
1. First, understand what the question is asking: {question['question']}
2. The key concept here is: {question.get('topic', 'this topic')}
3. The correct approach involves: {question.get('explanation', 'applying the right method')}

**Remember this tip:** 
Take your time with each step and double-check your work. Practice makes perfect!

🌟 **You're making great progress!** Every mistake is a learning opportunity. Let's try another one!
"""
    
    def analyze_student_response(self, question, student_answer, conversation_context="", subject="mathematics"):
        """Use Gemini to analyze student response with advanced understanding"""
        
        prompt = f"""
        As an AI tutor specializing in {subject}, analyze the student's response to this question.
        
        SUBJECT: {subject}
        QUESTION: {question['question']}
        CORRECT ANSWER: {question['answer']}
        STUDENT'S ANSWER: "{student_answer}"
        CONVERSATION CONTEXT: {conversation_context}
        QUESTION TOPIC: {question.get('topic', 'general')}
        
        Analyze and return ONLY a JSON object with this exact structure:
        {{
            "is_correct": true/false,
            "sentiment": "positive/negative/neutral",
            "confidence_score": 0.0-1.0,
            "understanding_level": "high/medium/low",
            "specific_misconceptions": ["list any subject-specific misconceptions"],
            "personalized_feedback": "specific feedback for this student in {subject}",
            "suggested_next_steps": "what to do next in {subject} learning",
            "subject_specific_insights": "insights about the student's {subject} understanding",
            "learning_gap": "specific concept or skill that needs improvement"
        }}
        
        Consider:
        - Is the answer correct for {subject}?
        - What's the emotional tone? 
        - Are there common {subject} misconceptions?
        - How well does the student understand this {subject} concept?
        - Provide {subject}-specific feedback and guidance.
        """
        
        try:
            response = self.model.generate_content(prompt)
            response_text = response.text.strip()
            
            # Extract JSON from response
            if '```json' in response_text:
                response_text = response_text.split('```json')[1].split('```')[0]
            elif '```' in response_text:
                response_text = response_text.split('```')[1]
            
            analysis = json.loads(response_text)
            return analysis
            
        except Exception as e:
            print(f"Error analyzing {subject} response: {e}")
            return self.fallback_analysis(question, student_answer, subject)
    
    def fallback_analysis(self, question, student_answer, subject):
        """Fallback analysis if Gemini fails"""
        from .nlp_processor import SimpleNLP
        nlp = SimpleNLP()
        
        is_correct = str(student_answer).strip().lower() == str(question['answer']).lower()
        sentiment = nlp.analyze_sentiment(student_answer)
        
        return {
            "is_correct": is_correct,
            "sentiment": sentiment,
            "confidence_score": 0.5,
            "understanding_level": "medium",
            "specific_misconceptions": [],
            "personalized_feedback": f"Good effort in {subject}! Let's review this concept.",
            "suggested_next_steps": f"practice more {subject} problems",
            "subject_specific_insights": f"showing progress in {subject}",
            "learning_gap": "basic concept understanding"
        }
    
    def generate_subject_explanation(self, question, student_misconceptions=None, subject="mathematics"):
        """Generate a subject-specific explanation using Gemini"""
        
        misconception_text = ""
        if student_misconceptions:
            misconception_text = f"The student seems to have these {subject} misconceptions: {', '.join(student_misconceptions)}"
        
        prompt = f"""
        As a supportive {subject} tutor, explain this {subject} concept in a simple, engaging way.
        
        SUBJECT: {subject}
        QUESTION: {question['question']}
        CORRECT ANSWER: {question['answer']}
        TOPIC: {question.get('topic', 'general')}
        {misconception_text}
        
        Provide a clear, step-by-step explanation that would help a student understand this {subject} concept.
        Focus on {subject}-specific learning strategies.
        Keep it friendly, encouraging, and focused on building {subject} understanding.
        """
        
        try:
            response = self.model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"Error generating {subject} explanation: {e}")
            return question.get('explanation', f'Let me explain this {subject} concept in a different way.')
    
    def get_subject_topics(self, subject, difficulty=None):
        """Get available topics for a subject"""
        if subject not in self.subjects:
            return []
        
        if difficulty:
            return self.subjects[subject].get(difficulty, [])
        else:
            # Return all topics across difficulties
            all_topics = []
            for diff in ['easy', 'medium', 'hard']:
                all_topics.extend(self.subjects[subject].get(diff, []))
            return list(set(all_topics))  # Remove duplicates