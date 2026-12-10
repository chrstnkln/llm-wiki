"""Regression coverage for trace, citation safeguards, and persistent imports."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from llm_wiki.agent import ACTION_SCHEMA, EXAMPLES, Retrieval, query
from llm_wiki.compiler import SAMPLE, compile_document, review_claims
from llm_wiki.model import DEFAULT_MODEL, RESPONSES_URL, Model
from llm_wiki.server import handler_for
from llm_wiki.wiki import Wiki, Workspace, seed_data


class Responses:
    name = "Test model"

    def __init__(self, *responses):
        self.responses = iter(responses)

    def ask(self, instructions, *, schema, **context):
        response = next(self.responses)
        if "action" in response:
            return {"step": response, "_usage": {"input_tokens": 10, "output_tokens": 5}}
        return response


class FakeSocket:
    """Let BaseHTTPRequestHandler handle real HTTP messages without opening a listening port."""

    def __init__(self, request):
        self.request = BytesIO(request)
        self.response = BytesIO()

    def makefile(self, mode, buffering=None):
        return self.request

    def sendall(self, value):
        self.response.write(value)


class WikiTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Workspace(Path(self.temp.name) / "wiki.sqlite")

    def wiki(self):
        return Wiki(self.db.read()[1])

    def test_seed_links_sources_and_indexes(self):
        wiki = self.wiki()
        self.assertEqual(len(wiki.pages), 40)
        for key, page in wiki.pages.items():
            for linked in page["links"]:
                self.assertIn(key, wiki.pages[linked]["links"])
            for fact in page["facts"]:
                self.assertIn(fact["quote"], wiki.sources[fact["source"]]["text"])
        self.assertEqual("lunar-roving-vehicle", wiki.search("lunar rover")[0]["id"])
        self.assertEqual(11, len(wiki.read(["_index/Mission"])[0]["pages"]))
        self.assertIn("[[apollo-15]]", wiki.markdown("lunar-roving-vehicle"))

    def test_trace_requires_progressive_reads_before_replying(self):
        model = Responses(
            {"action": "search", "query": "lunar rover"},
            {"action": "read", "ids": ["lunar-roving-vehicle"], "via": []},
            {"action": "check", "sufficient": True, "detail": "Rover record is enough."},
            {"action": "answer", "items": [{"text": "Premature answer", "citations": ["lunar-roving-vehicle"]}]},
            {"action": "read", "ids": ["apollo-15", "apollo-16", "apollo-17"],
             "via": [{"page": mission, "from_page": "lunar-roving-vehicle"}
                     for mission in ("apollo-15", "apollo-16", "apollo-17")]},
            {"action": "read", "ids": ["hadley-apennine", "descartes-highlands", "taurus-littrow"],
             "via": [{"page": site, "from_page": mission} for site, mission in [
                 ("hadley-apennine", "apollo-15"), ("descartes-highlands", "apollo-16"),
                 ("taurus-littrow", "apollo-17"),
             ]]},
            {"action": "check", "sufficient": True, "detail": "Rover missions and their sites are covered."},
            {"action": "answer", "items": [{"text": "Apollo 15 landed at Hadley–Apennine.",
                                           "citations": ["apollo-15", "hadley-apennine"]}]},
        )
        events = list(query(self.wiki(), EXAMPLES[0]["question"], model))
        via = [edge for event in events if event["type"] == "read" for edge in event["edges"]]
        self.assertIn({"from": "lunar-roving-vehicle", "to": "apollo-15"}, via)
        self.assertIn({"from": "apollo-15", "to": "hadley-apennine"}, via)
        first_check = next(event for event in events if event["type"] == "check")
        self.assertFalse(first_check["sufficient"])
        self.assertIn("0 of 3", first_check["detail"])
        self.assertNotIn("Premature answer", json.dumps(events))
        self.assertEqual(4, events[-1]["calls"])
        self.assertEqual(8, events[-1]["rounds"])
        self.assertEqual(120, events[-1]["tokens"])
        self.assertEqual(3, events[-1]["coverage"]["verified_endpoints"])
        self.assertEqual(["apollo-15", "hadley-apennine"], events[-1]["items"][0]["citations"])

    def test_example_paths_exist_and_batch_reads_do_not_count_as_hops(self):
        examples = {
            "rovers": [
                ["lunar-roving-vehicle", "apollo-15", "hadley-apennine"],
                ["lunar-roving-vehicle", "apollo-16", "descartes-highlands"],
                ["lunar-roving-vehicle", "apollo-17", "taurus-littrow"],
            ],
            "rescue": [["apollo-13", "oxygen-tank-failure", "aquarius"]],
            "rehearsal": [["apollo-10", "eugene-cernan", "apollo-17"]],
            "surveyor": [["surveyor-3", "apollo-12", "ocean-of-storms"]],
            "landings": [
                ["lunar-landings", "apollo-11", "sea-of-tranquility"],
                ["lunar-landings", "apollo-17", "taurus-littrow"],
            ],
        }
        for example in EXAMPLES:
            with self.subTest(example=example["id"]):
                paths = examples[example["id"]]
                run = Retrieval(self.wiki(), example["question"])
                run.read(list(dict.fromkeys(page for path in paths for page in path)))
                self.assertFalse(run.check(True, "Only one read.")["sufficient"])
                # Attempt to read both link levels together after preloading the pages.
                via = {child: parent for path in paths for parent, child in zip(path, path[1:])}
                run.read(list(via), via)
                self.assertFalse(run.check(True, "Both link levels in one call.")["sufficient"])
                # A later read of the endpoints makes the chain progressive.
                parents = {site: mission for _, mission, site in paths}
                run.read(list(parents), parents)
                self.assertTrue(run.check(True, "Verified in order.")["sufficient"])

    def test_search_score_breakdown_matches_ranking(self):
        result = self.wiki().search("lunar rover")[0]
        self.assertEqual(result["id"], "lunar-roving-vehicle")
        self.assertEqual(result["score_parts"], {"title_alias": 14, "metadata": 0, "body": 0, "phrase": 20})
        self.assertEqual(result["score"], sum(result["score_parts"].values()))
        result = next(page for page in self.wiki().search("covered") if page["id"] == "lunar-roving-vehicle")
        self.assertEqual(result["score_parts"]["body"], 0.3)

    @staticmethod
    def compiler_reply(title="Apollo 12 field note", key="apollo-12-field-note"):
        quote = SAMPLE["text"].split("\n\n")[0]
        proposal = {"pages": [{"id": key, "title": title, "kind": "Source note", "aliases": [],
                               "links": ["apollo-12"], "facts": [
                                   {"label": "Landing site", "text": quote, "quote": quote},
                               ]}]}
        return Responses(proposal, {"issues": []})

    def test_repair_persists_and_repeat_is_idempotent(self):
        events = list(compile_document(self.db, SAMPLE["title"], SAMPLE["text"], self.compiler_reply()))
        self.assertEqual("done", events[-1]["stage"])
        self.assertIn("apollo-12-field-note", self.wiki().pages["apollo-12"]["links"])
        self.assertNotIn("surveyor-iii-mirror", self.wiki().pages["apollo-12-field-note"]["links"])
        revision, data = self.db.read()
        issue = next(iter(data["issues"].values()))
        self.assertEqual(("dangling_link", "closed"), (issue["type"], issue["status"]))
        repeated = list(compile_document(self.db, SAMPLE["title"], SAMPLE["text"], Responses()))
        self.assertEqual("Already compiled", repeated[-1]["label"])
        self.assertEqual(revision, self.db.read()[0])
        later = list(compile_document(
            self.db, "Another note", SAMPLE["text"].split("\n\n")[0],
            self.compiler_reply("Another note", "another-note"),
        ))
        self.assertTrue(any(event["stage"] == "constraints" for event in later))
        self.assertEqual(1, len(self.db.read()[1]["issues"]))

    def test_model_cannot_cite_or_read_unseen_pages(self):
        model = Responses(
            {"action": "read", "ids": ["apollo-17"]},
            {"action": "search", "query": "Apollo 11"},
            {"action": "read", "ids": ["apollo-11"]},
            {"action": "check", "sufficient": True},
            {"action": "answer", "items": [{"text": "Untrusted", "citations": ["invented"]}]},
            {"action": "answer", "items": [{"text": "It landed on July 20, 1969.", "citations": ["apollo-11"]}]},
        )
        events = list(query(self.wiki(), "When did Apollo 11 land?", model))
        self.assertEqual(2, events[-1]["calls"])
        self.assertEqual(["apollo-11"], events[-1]["items"][0]["citations"])
        self.assertNotIn("Untrusted", json.dumps(events))

    def test_model_can_resolve_a_held_claim_on_later_review(self):
        source = "Apollo 12 landed near the Surveyor 3 probe in November 1969."
        proposal = {"pages": [{"id": "apollo-12", "title": "Apollo 12", "facts": [
            {"label": "probe", "text": source, "quote": source},
        ]}]}
        blocked = Responses(proposal, {"issues": [{"index": 0, "type": "contradiction", "detail": "Review this date."}]})
        list(compile_document(self.db, "Landing note", source, blocked))
        _, data = self.db.read()
        issues = review_claims(data, Responses({"issues": []}))
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["status"], "closed")
        self.assertIn(source, [fact["text"] for fact in data["pages"]["apollo-12"]["facts"]])

    def test_revision_guard_prevents_lost_writes(self):
        first_rev, first = self.db.read()
        self.db.commit(first_rev, first)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.db.commit(first_rev, seed_data())

    def request(self, method, path, body=None, model=None, host="localhost"):
        payload = json.dumps(body).encode() if body is not None else b""
        client = FakeSocket(f"{method} {path} HTTP/1.1\r\nHost: {host}\r\n"
                            f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                            "Connection: close\r\n\r\n".encode() + payload)
        handler = handler_for(self.db, model)
        handler.log_message = lambda *args: None
        handler(client, ("127.0.0.1", 1), None)
        return client.response.getvalue().split(b"\r\n\r\n", 1)

    def test_browser_api_routes(self):
        headers, page = self.request("GET", "/")
        self.assertIn(b"200 OK", headers)
        self.assertIn(b"Execution trace", page)
        _, meta = self.request("GET", "/api/state")
        self.assertEqual(40, json.loads(meta)["pages"])
        openai = Responses(
            {"action": "search", "query": "Apollo 15"},
            {"action": "read", "ids": ["apollo-15"], "via": []},
            {"action": "check", "sufficient": True, "detail": "Page contains the landing site."},
            {"action": "answer", "items": [{"text": "Apollo 15 landed at Hadley–Apennine.",
                                           "citations": ["apollo-15"]}]},
        )
        payload = {"question": "Where did Apollo 15 land?"}
        headers, stream = self.request("POST", "/api/query", payload, openai)
        self.assertIn(b"application/x-ndjson", headers)
        self.assertEqual("answer", json.loads(stream.splitlines()[-1])["type"])
        _, detail = self.request("GET", "/api/pages/apollo-15")
        self.assertIn("## Facts", json.loads(detail)["markdown"])
        _, result = self.request("POST", "/api/compile", SAMPLE, self.compiler_reply())
        self.assertEqual("Wiki updated", json.loads(result.splitlines()[-1])["label"])
        _, issues = self.request("GET", "/api/errors")
        self.assertEqual("closed", json.loads(issues)[0]["status"])

    def test_missing_key_blocks_query_and_import(self):
        for path, data in [("/api/query", {"question": EXAMPLES[0]["question"]}), ("/api/compile", SAMPLE)]:
            headers, body = self.request("POST", path, data)
            self.assertIn(b"503 Service Unavailable", headers)
            self.assertIn("OPENAI_API_KEY", json.loads(body)["error"])
        _, state = self.request("GET", "/api/state")
        self.assertIsNone(json.loads(state)["model"])

    def test_model_only_accepts_local_requests_without_mode_override(self):
        payload = {"question": EXAMPLES[0]["question"]}
        headers, _ = self.request("POST", "/api/query", payload, Responses(), host="another.test")
        self.assertIn(b"403 Forbidden", headers)
        headers, _ = self.request("POST", "/api/query", {**payload, "mode": "offline"}, Responses())
        self.assertIn(b"400 Bad Request", headers)

    def test_transport_uses_openai_responses_and_strict_schema(self):
        provider = Model(DEFAULT_MODEL, "test-secret")
        step = {"step": {"action": "search", "query": "Apollo 15"}}
        payload = {"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(step)}]},
        ], "usage": {"input_tokens": 82, "output_tokens": 14}}
        with patch("llm_wiki.model.urlopen", return_value=BytesIO(json.dumps(payload).encode())) as send:
            result = provider.ask("Retrieve", schema=ACTION_SCHEMA, question="Where did Apollo 15 land?")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, RESPONSES_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        params = json.loads(request.data)
        self.assertEqual(params["model"], DEFAULT_MODEL)
        self.assertTrue(params["text"]["format"]["strict"])
        self.assertFalse(params["store"])
        self.assertEqual(result["step"], step["step"])
        self.assertEqual(result["_usage"], {"input_tokens": 82, "output_tokens": 14})

    def test_auth_error_does_not_expose_api_key(self):
        error = HTTPError(RESPONSES_URL, 401, "bad key", {}, BytesIO(b"private credential"))
        with patch("llm_wiki.model.urlopen", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, r"OpenAI rejected the API key") as caught:
                Model(DEFAULT_MODEL, "private credential").ask("Retrieve", schema=ACTION_SCHEMA)
        self.assertNotIn("private credential", str(caught.exception))
