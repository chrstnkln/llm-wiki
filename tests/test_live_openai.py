"""Opt-in OpenAI smoke test using the real Responses API."""

import os
import unittest

from llm_wiki.agent import EXAMPLES, query
from llm_wiki.model import Model
from llm_wiki.wiki import Wiki, seed_data


@unittest.skipUnless(os.environ.get("LLM_WIKI_LIVE_TEST") == "1", "requires live OpenAI access")
class LiveOpenAITests(unittest.TestCase):
    def test_rover_question_follows_links_and_returns_citations(self):
        model = Model.from_env()
        self.assertIsNotNone(model, "Load OPENAI_API_KEY before running the live test")
        question = next(example["question"] for example in EXAMPLES if example["id"] == "rovers")
        events = list(query(Wiki(seed_data()), question, model))
        answer = events[-1]
        reads = [event for event in events if event["type"] == "read"]
        self.assertGreaterEqual(len(reads), 3)
        self.assertGreaterEqual(answer["calls"], 4)
        self.assertGreater(answer["tokens"], 0)
        self.assertTrue(answer["coverage"]["complete"])
        self.assertEqual(answer["coverage"]["verified_endpoints"], 3)
        self.assertTrue(answer["items"], "Expected a cited answer from OpenAI")
        cited = {page for item in answer["items"] for page in item["citations"]}
        self.assertTrue(cited)
        opened = {page["id"] for read in reads for page in read["pages"]}
        self.assertLessEqual(cited, opened)
