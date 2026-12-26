"""Unit tests for the core, pure-Python logic in app.py.

Run with:  python -m unittest discover -s tests
"""
import sys
import os
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app  # noqa: E402


class AgentInstructionsTest(unittest.TestCase):
    def test_required_keys_present(self):
        required = {
            "agent_name", "agent_role", "agent_tagline", "empathy_level",
            "communication_style", "response_length", "safe_messaging_guidelines",
            "crisis_detection", "always_recommend_professional",
            "avoid_toxic_positivity", "validate_feelings_first",
            "use_inclusive_language", "use_affirmations", "use_grounding_techniques",
            "specializations", "awareness_topics", "self_care_categories",
            "stress_scale_questions", "crisis_resources",
        }
        for key in required:
            self.assertIn(key, app.AGENT_INSTRUCTIONS, f"missing key: {key}")

    def test_identity_values(self):
        self.assertEqual(app.AGENT_INSTRUCTIONS["agent_name"], "Serenity")
        self.assertEqual(app.AGENT_INSTRUCTIONS["agent_role"],
                         "Mental Health Awareness & Wellness Educator")

    def test_crisis_resources_cover_regions(self):
        for region in ("India", "US", "UK", "Global"):
            self.assertIn(region, app.AGENT_INSTRUCTIONS["crisis_resources"])

    def test_question_bank_has_ten_questions(self):
        questions = app.AGENT_INSTRUCTIONS["stress_scale_questions"]
        self.assertEqual(len(questions), 10)

    def test_self_care_categories_non_empty(self):
        self.assertTrue(len(app.AGENT_INSTRUCTIONS["self_care_categories"]) >= 1)


class SystemPromptTest(unittest.TestCase):
    def test_prompt_contains_identity_and_policies(self):
        prompt = app.build_system_prompt()
        self.assertIn(app.AGENT_INSTRUCTIONS["agent_name"], prompt)
        self.assertIn("warm, empathetic yet professional", prompt)
        self.assertIn("high empathy", prompt)
        self.assertIn("Follow safe messaging guidelines for suicide and self-harm.", prompt)
        self.assertIn("Always recommend professional help when relevant.", prompt)
        self.assertIn("Validate the user's feelings before offering advice.", prompt)
        self.assertIn("Avoid toxic positivity; acknowledge pain and difficulty.", prompt)
        self.assertIn("Use inclusive, non-stigmatising language.", prompt)

    def test_prompt_lists_specializations_and_crisis_resources(self):
        prompt = app.build_system_prompt()
        for spec in app.AGENT_INSTRUCTIONS["specializations"]:
            self.assertIn(spec, prompt)
        for region, line in app.AGENT_INSTRUCTIONS["crisis_resources"].items():
            self.assertIn(region, prompt)
            self.assertIn(line, prompt)

    def test_prompt_states_non_therapist_boundary(self):
        prompt = app.build_system_prompt()
        self.assertIn("NOT a therapist or doctor", prompt)


class DetectCrisisTest(unittest.TestCase):
    def test_detects_crisis_keywords(self):
        for text in ("I want to die", "help me end my life",
                     "thinking about suicide", "self-harm", "can't go on",
                     "I am cutting myself"):
            self.assertTrue(app.detect_crisis(text), msg=text)

    def test_ignores_ordinary_text(self):
        for text in ("I had a good day", "feeling a bit anxious lately",
                      "work is busy but fine", ""):
            self.assertFalse(app.detect_crisis(text), msg=text)

    def test_is_case_insensitive(self):
        self.assertTrue(app.detect_crisis("SUICIDE is a thought I had"))


class CallWatsonxTest(unittest.TestCase):
    def test_without_api_key_returns_demo_mode_message(self):
        original = app.IBM_API_KEY
        try:
            app.IBM_API_KEY = ""
            reply = app.call_watsonx("hello", [])
            self.assertIn("demo mode", reply)
        finally:
            app.IBM_API_KEY = original

    def test_placeholder_api_key_also_returns_demo_mode(self):
        original = app.IBM_API_KEY
        try:
            app.IBM_API_KEY = "your_ibm_api_key_here"
            reply = app.call_watsonx("hello", [])
            self.assertIn("demo mode", reply)
        finally:
            app.IBM_API_KEY = original


class InitStateTest(unittest.TestCase):
    def test_init_state_sets_defaults(self):
        # init_state() already ran at import; calling it must not raise and
        # must not clobber existing session state.
        app.init_state()
        self.assertIn("active_tab", app.st.session_state)
        self.assertFalse(app.st.session_state["assessment_done"])


if __name__ == "__main__":
    unittest.main()
