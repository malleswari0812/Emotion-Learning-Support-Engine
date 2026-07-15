"""
Gemini Engine Module for Emotion Detection & Personalized Learning Support Engine.

Integrates Google's Generative AI SDK (google-generativeai) to build 
personalized, emotion-aware study strategies. 
Handles credentials checks, network exceptions, and falls back to offline 
mock strategies gracefully.
"""

import google.generativeai as genai
from typing import Optional
from app.logger import get_logger
from app.config import GEMINI_API_KEY

logger = get_logger(__name__)

class GeminiLearningSupportEngine:
    """
    Manages prompt construction and live queries to Google Gemini API models.
    Supports a high-fidelity local markdown generator fallback for offline environments.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        """
        Initializes the Gemini API interface and registers model configurations.

        Args:
            api_key (Optional[str]): Gemini API key. Defaults to GEMINI_API_KEY config.
        """
        self.api_key = api_key or GEMINI_API_KEY
        self.is_active = False
        
        if not self.api_key or self.api_key == "YOUR_API_KEY":
            logger.warning("Gemini API Key is missing or default template string. Running in OFFLINE mock fallback mode.")
            return

        try:
            # Configure the official SDK
            genai.configure(api_key=self.api_key)
            # Use gemini-1.5-flash as the latest standard fast model
            self.model = genai.GenerativeModel("gemini-1.5-flash")
            self.is_active = True
            logger.info("Successfully initialized Google Gemini API connection.")
        except Exception as e:
            logger.error(f"Failed to configure Google Gemini SDK: {e}. Falling back to mock generator.", exc_info=True)

    def _generate_mock_fallback(self, problem: str, emotion: str, confidence: float = 1.0) -> str:
        """
        Local generator fallback providing pre-designed markdown responses.
        """
        problem_cleaned = problem.strip()
        logger.info(f"Generating mock support plan (API fallback triggered; confidence: {confidence:.4f}).")
        
        if emotion == "Confused":
            return (
                f"### 💡 Conceptual Breakdown: Understanding **'{problem_cleaned}'** (Offline Fallback)\n\n"
                f"It is completely natural to feel confused when tackling this topic! Let's clear the fog using an analogy.\n\n"
                f"#### 🔍 The Analogy: The Russian Nesting Doll (Matryoshka)\n"
                f"Think of **'{problem_cleaned}'** like a nesting doll. To solve the big puzzle, you open it to find a smaller version "
                f"of the exact same puzzle inside. You keep opening smaller dolls until you reach the base case—which "
                f"cannot be opened further. Once you solve that tiny case, you assemble all the dolls back together to complete the puzzle.\n\n"
                f"#### 🛠️ Step-by-Step Learning Action Items:\n"
                f"1. **Isolate the Base Case**: Find the simplest input where the problem requires no work.\n"
                f"2. **Write down the rule**: How do you shrink your problem size by one step?\n"
                f"3. **Visualize with a diagram**: Trace the call stack on a sheet of paper.\n\n"
                f"> [!TIP]\n"
                f"> **Tutor Tip:** Master the base case first. Don't trace all recursion frames in your head."
            )
        elif emotion == "Frustrated":
            return (
                f"### 🧘 Let's Decompress & Simplify: **'{problem_cleaned}'** (Offline Fallback)\n\n"
                f"I hear you, and it is incredibly frustrating when code or concepts don't cooperate. "
                f"Let's hit pause on the complexity, strip away the noise, and tackle this in bite-sized pieces.\n\n"
                f"#### 🚧 Checkpoint Steps:\n"
                f"1. **Write plain English pseudocode first.** Do not write a single line of real code yet.\n"
                f"2. **Dry run manually** with a single character input.\n"
                f"3. **Add simple print statements** to inspect variables state-by-state.\n\n"
                f"> [!IMPORTANT]\n"
                f"> **Remember:** Bugs are not failures; they are clues. You are capable of solving this!"
            )
        elif emotion == "Curious":
            return (
                f"### 🚀 Deep Dive & Exploratory Challenge: **'{problem_cleaned}'** (Offline Fallback)\n\n"
                f"Fantastic! Since you're curious about **'{problem_cleaned}'**, let's jump straight into the engineering architecture.\n\n"
                f"#### ⚙️ Under the Hood:\n"
                f"How does the compiler allocate memory frames for this concept? How does CPU caching affect execution?\n\n"
                f"#### 🏆 Extreme Challenge:\n"
                f"Analyze the time and space complexity (Big-O) of your current implementation. Can you write an iterative solver to save heap allocation overhead?\n\n"
                f"> [!TIP]\n"
                f"> **Challenge:** Benchmark execution speed using Python's `timeit` module."
            )
        elif emotion == "Confident":
            return (
                f"### ⚡ Masterclass Challenge: Testing Your Limits on **'{problem_cleaned}'** (Offline Fallback)\n\n"
                f"Excellent! Since you feel confident about **'{problem_cleaned}'**, let's verify your mastery. A senior engineer designs for edge cases.\n\n"
                f"#### 🛠️ Robustness Checklist:\n"
                f"- **Edge Cases**: Null values, empty lists, extreme overflow integers.\n"
                f"- **Concurrency**: Thread safety limits and locks.\n"
                f"- **Test Suite**: Write 5 different test assertion test-cases using `pytest`.\n"
            )
        else: # Bored
            return (
                f"### 🎮 Gamified Challenge: Bringing **'{problem_cleaned}'** to Life (Offline Fallback)\n\n"
                f"Theoretical definitions can be a bit dry. Let's look at how **'{problem_cleaned}'** is actually used in video games pathfinding and search trees!\n\n"
                f"#### 🚀 Mini-Project Idea:\n"
                f"Implement a simple text-based maze solver using this algorithm. It's like guiding an AI character through a dungeon!"
            )

    def generate_support(self, problem: str, emotion: str, confidence: float = 1.0) -> str:
        """
        Queries Gemini API using emotion-aware prompt guidelines. 
        Falls back to local mock configurations if connection fails.

        Args:
            problem (str): The academic study topic.
            emotion (str): The detected learning emotion.
            confidence (float): The prediction confidence score.

        Returns:
            str: Markdown educational support response.
        """
        problem_cleaned = problem.strip()
        if not problem_cleaned:
            return "No study query provided. Please ask a question."

        if not self.is_active:
            return self._generate_mock_fallback(problem_cleaned, emotion, confidence)

        # Build prompt guidelines
        prompt = (
            f"You are an empathetic, expert AI Tutor. The student has submitted this study query: '{problem_cleaned}'.\n"
            f"Their detected emotional learning state is: '{emotion}' (classified with {confidence * 100:.1f}% confidence).\n\n"
            f"Please write a supportive, personalized tutoring guide. Structure your answer using the following Markdown headers:\n"
            f"1. An emotion-aware explanation (matching their emotional state: Confused -> clear analogies; Frustrated -> break down, validate struggle; Curious -> architectural deep dives; Confident -> edge cases; Bored -> game/real world link).\n"
            f"2. A personalized learning plan.\n"
            f"3. A step-by-step study strategy.\n"
            f"4. A motivational tip.\n"
            f"5. Suggested next learning resources (links, topics, or books).\n\n"
            f"Keep your tone highly supportive, and format nicely using Markdown. Do not include boilerplate warnings."
        )

        try:
            logger.info("Querying Gemini API model...")
            # Query Gemini model
            response = self.model.generate_content(prompt)
            if response.text:
                logger.info("Successfully fetched Gemini response.")
                return response.text
            else:
                raise ValueError("Gemini returned empty response text.")
        except Exception as e:
            logger.error(f"Gemini API query failed: {e}. Falling back to offline strategy.", exc_info=True)
            return self._generate_mock_fallback(problem_cleaned, emotion, confidence)
