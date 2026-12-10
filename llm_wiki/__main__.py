"""Run the web demo or use the same tools from the command line."""

import argparse
import json
from pathlib import Path
import sys

from .agent import query
from .compiler import compile_document
from .model import MISSING_KEY, Model
from .server import serve
from .wiki import Wiki, Workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".workspace/wiki.sqlite"))
    commands = parser.add_subparsers(dest="command")
    web = commands.add_parser("serve", help="Start the presentation interface")
    web.add_argument("--port", type=int, default=8000)
    ask = commands.add_parser("query", help="Ask a question and print the tool trace")
    ask.add_argument("question")
    ingest = commands.add_parser("ingest", help="Compile a text or Markdown document")
    ingest.add_argument("file", type=Path)
    ingest.add_argument("--title")
    export = commands.add_parser("export", help="Export linked Markdown and source archives")
    export.add_argument("directory", type=Path)
    args = parser.parse_args()
    workspace = Workspace(args.db)
    model = Model.from_env()
    if args.command in ("query", "ingest") and model is None:
        parser.error(MISSING_KEY)
    if args.command in (None, "serve"):
        serve(workspace, model, getattr(args, "port", 8000))
    elif args.command == "query":
        _, data = workspace.read()
        for event in query(Wiki(data), args.question, model):
            print(json.dumps(event, ensure_ascii=False))
    elif args.command == "ingest":
        for event in compile_document(workspace, args.title or args.file.stem,
                                      args.file.read_text(), model):
            print(json.dumps(event, ensure_ascii=False))
    elif args.command == "export":
        _, data = workspace.read()
        wiki = Wiki(data)
        args.directory.mkdir(parents=True, exist_ok=True)
        for key in wiki.pages:
            (args.directory / f"{key}.md").write_text(wiki.markdown(key), encoding="utf-8")
        sources = args.directory / "sources"
        sources.mkdir(exist_ok=True)
        for key, source in wiki.sources.items():
            (sources / f"{key}.md").write_text(
                f"# {source['title']}\n\n{source['url']}\n\n{source['text']}\n", encoding="utf-8")
        index = "\n".join(f"- [[{entry['id']}]] · {entry['kind']}" for entry in wiki.catalog())
        (args.directory / "_index.md").write_text(f"# Wiki directory\n\n{index}\n", encoding="utf-8")
        print(f"Exported {len(wiki.pages)} pages and source archives to {args.directory}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
