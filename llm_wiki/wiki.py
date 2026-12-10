"""Storage, structured search, and the wiki's read tools."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

PAGE_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
WIKILINK = re.compile(r"\[\[([a-z0-9]+(?:-[a-z0-9]+)*)\]\]")
STOP = set("a an and are as at by did do does for from had has how i in into is it of on or that the their this to using was were what when where which who with would".split())


def tokenize(text):
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in STOP]


def slug(title):
    return "-".join(re.findall(r"[a-z0-9]+", title.casefold()))[:72].rstrip("-")


def seed_data():
    rows = json.loads(Path(__file__).with_name("apollo.json").read_text())
    pages, sources = {}, {}
    for row in rows:
        key = row["id"]
        source_id = f"nasa-{key}"
        facts = [
            {"label": label, "text": text, "source": source_id, "quote": text}
            for label, text in row["facts"].items()
        ]
        pages[key] = {field: row[field] for field in ("id", "title", "kind", "aliases", "links")}
        pages[key].update(summary=facts[0]["text"], facts=facts)
        sources[source_id] = {
            "id": source_id, "title": f"NASA · {row['title']}", "url": row["url"],
            "text": "\n\n".join(fact["text"] for fact in facts), "kind": "Source digest",
        }
    return {"pages": pages, "sources": sources, "issues": {}, "imports": {}}


class Workspace:
    """Persist each complete revision transactionally, including its citations and issues."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("CREATE TABLE IF NOT EXISTS wiki (id INTEGER PRIMARY KEY, rev INTEGER, data TEXT)")
            if db.execute("SELECT id FROM wiki WHERE id = 1").fetchone() is None:
                db.execute("INSERT OR IGNORE INTO wiki VALUES (1, 0, ?)", (json.dumps(seed_data()),))

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def read(self):
        with self.connect() as db:
            rev, data = db.execute("SELECT rev, data FROM wiki WHERE id = 1").fetchone()
        return rev, json.loads(data)

    def commit(self, revision, data):
        with self.connect() as db:
            changed = db.execute(
                "UPDATE wiki SET rev = rev + 1, data = ? WHERE id = 1 AND rev = ?",
                (json.dumps(data, ensure_ascii=False), revision),
            ).rowcount
        if changed != 1:
            raise ValueError("The wiki changed during compilation. Run the import again.")
        return revision + 1


class Wiki:
    def __init__(self, data):
        self.pages = deepcopy(data["pages"])
        self.sources = data["sources"]
        for page in self.pages.values():
            for target in page["links"]:
                neighbor = self.pages.get(target)
                if neighbor and page["id"] not in neighbor["links"]:
                    neighbor["links"].append(page["id"])

    def catalog(self, kind=None):
        return sorted(
            (brief(page) for page in self.pages.values() if kind is None or page["kind"] == kind),
            key=lambda page: (page["kind"], page["title"]),
        )

    def search(self, query, limit=5):
        tokens = tokenize(query)
        if not tokens:
            return []
        query_text = " ".join(tokens)
        terms = set(tokens)
        ranked = []
        for page in self.pages.values():
            heading = [page["title"], *page["aliases"]]
            headline_words = set(tokenize(" ".join(heading)))
            metadata_words = set(tokenize(f"{page['kind']} {page['summary']}"))
            body = Counter(tokenize(" ".join(fact["text"] for fact in page["facts"])))
            name_hits = terms & headline_words
            metadata_hits = (terms - name_hits) & metadata_words
            unmatched = terms - name_hits - metadata_hits
            phrases = [" ".join(tokenize(value)) for value in heading]
            phrase_bonus = max(
                (20 if phrase == query_text else 10
                 for phrase in phrases if phrase and f" {phrase} " in f" {query_text} "),
                default=0,
            )
            score_parts = {
                "title_alias": 7 * len(name_hits),
                "metadata": 3 * len(metadata_hits),
                "body": round(sum(min(body[word], 2) * 0.3 for word in unmatched), 1),
                "phrase": phrase_bonus,
            }
            score = round(sum(score_parts.values()), 1)
            if score:
                ranked.append({**brief(page), "score": score, "score_parts": score_parts})

        return sorted(ranked, key=lambda page: (-page["score"], page["title"]))[:limit]

    def read(self, ids):
        results = []
        for key in ids:
            if key == "_index" or key.startswith("_index/"):
                kind = key.partition("/")[2] or None
                results.append({
                    "id": key, "title": f"{kind} directory" if kind else "Wiki directory",
                    "kind": "Directory", "pages": self.catalog(kind),
                })
            elif key in self.pages:
                page = deepcopy(self.pages[key])
                page["related"] = [brief(self.pages[target]) for target in page["links"] if target in self.pages]
                page["sources"] = [deepcopy(self.sources[source_id]) for source_id in
                                   dict.fromkeys(fact["source"] for fact in page["facts"])
                                   if source_id in self.sources]
                results.append(page)
        return results

    def markdown(self, key):
        page = self.pages[key]
        metadata = {field: page[field] for field in ("id", "title", "kind", "aliases", "summary")}
        parts = ["---", json.dumps(metadata, ensure_ascii=False), "---", "",
                 f"# {page['title']}", "", "## Facts", ""]
        parts += [f"- **{fact['label']}** · {fact['text']} [{fact['source']}]"
                  for fact in page["facts"]]
        parts += ["", "## Sources", ""]
        for source_id in dict.fromkeys(fact["source"] for fact in page["facts"]):
            source = self.sources[source_id]
            parts.append(f"- [{source['title']}]({source['url']})" if source["url"]
                         else f"- {source['title']} ({source_id})")
        parts += ["", "## Links", ""]
        parts += [f"- [[{neighbor}]]" for neighbor in page["links"]]
        return "\n".join([*parts, ""])


def brief(page):
    return {key: page[key] for key in ("id", "title", "kind", "summary")}


def fingerprint(*parts):
    return sha256("\0".join(parts).encode()).hexdigest()[:16]
