import argparse
import json

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    from . import service

    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    args = parser.parse_args()

    if args.cmd == "ingest":
        print(f"added {service.ingest()} chunks")
    else:
        print(json.dumps(service.ask(args.question).model_dump(), indent=2))


if __name__ == "__main__":
    main()
