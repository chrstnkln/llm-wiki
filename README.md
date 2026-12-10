# LLM Wiki · Apollo Program

A Python implementation of Ming et al.’s *Retrieval as Reasoning*. The wiki starts with 40 linked pages based on NASA records. OpenAI runs each query and source compilation. The interface shows the retrieval events and lets you open cited pages, their source excerpts, and their Markdown. [Paper](https://arxiv.org/abs/2605.25480) · [Independent reference implementation](https://github.com/detpecca/LLM-Wiki) · [NASA Apollo records](https://nssdc.gsfc.nasa.gov/planetary/lunar/apollo.html)

## Run locally

From the project directory, with Python 3.11+ and uv installed:

```sh
cp -n .env.example .env
chmod 600 .env
```

Open `.env` in your editor and fill in `OPENAI_API_KEY`. The key stays on the server and `.env` is ignored by Git. `OPENAI_MODEL` defaults to `gpt-5.4-mini`. [OpenAI model reference](https://developers.openai.com/api/docs/models/gpt-5.4-mini)

```sh
uv run --env-file .env --locked python -m llm_wiki serve
```

Open [the local app](http://127.0.0.1:8000). Use `serve --port 8001` if port 8000 is occupied. Opening the app and browsing the wiki require zero API calls. **Run query** and **Compile document** send the relevant inputs to OpenAI’s Responses API. [Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create)

## Presentation walkthrough

1. Under **Query**, choose **Rovers and landing sites** from **Multi-hop examples**. The model must open an entry page, follow links to missions, and then follow links to three distinct landing sites in later reads before it can answer. Open a trace row to inspect search scores, page IDs, or followed links. The trace also shows tool calls, model turns, token usage, and elapsed time.
2. Try **The Apollo 13 lifeboat** for a mission → failure event → spacecraft path, or **From rehearsal to landing** for a mission → astronaut → mission path. Each preset has an evidence path to verify. For a question you type yourself, the model chooses the appropriate amount of retrieval. Open an answer citation to inspect the linked page and its source.
3. In **Import**, load the sample source and compile it. The explicit invalid link is checked and removed before the document is saved. The **Error Book** records the finding and passes the constraint to later compilations.

The retrieval loop allows up to 15 search or read calls and stops searching after three consecutive empty results. OpenAI checks whether the retrieved evidence supports the question, and the application only accepts citations to opened pages. Compilation validates link targets and exact source excerpts, checks proposed claims, and writes the source, findings, and page updates as one SQLite revision.

## Search score

The score is a lexical ranking in raw points. Higher scores place a page closer to the top of the search results. Each distinct matching query word contributes 7 points for a title or alias, 3 for a category or summary, or 0.3 per occurrence in the page facts up to 0.6. A normalized title or alias phrase adds 20 points for an exact match or 10 when it occurs inside the query. The execution trace displays the contributing parts. Evidence sufficiency is assessed separately after the agent opens the pages.

## Tests

Run the deterministic suite without an API key:

```sh
uv run --locked python -m unittest discover -s tests -v
```

With a key in `.env` and network access to `api.openai.com`, the opt-in test verifies a real cited answer, at least three reads, and all three linked rover landing sites:

```sh
LLM_WIKI_LIVE_TEST=1 uv run --env-file .env --locked python -m unittest discover -s tests -p test_live_openai.py -v
```

## Command line

```sh
uv run --env-file .env --locked python -m llm_wiki query 'Which Apollo missions used the lunar rover, and where did they land?'
uv run --env-file .env --locked python -m llm_wiki ingest ./notes.md --title 'Apollo field notes'
uv run --locked python -m llm_wiki export ./wiki-export
```

The default workspace is `.workspace/wiki.sqlite`. To start with a fresh copy of the Apollo corpus, pass `--db .workspace/rehearsal.sqlite` before the `serve` command.
