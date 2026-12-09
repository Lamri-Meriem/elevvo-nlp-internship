"""Command-line interface for extractive QA.

Examples
    python cli.py -f passage.txt -q "Who was the commander of Apollo 11?"
    python cli.py -f passage.txt                      # interactive: type questions, empty line to quit
    python cli.py -c "Paris is the capital of France." -q "What is the capital of France?" -k 3
"""
import argparse
import sys

from qa_core import MODELS, answer, load_qa


def main():
    ap = argparse.ArgumentParser(description="Ask a question about a passage (extractive QA).")
    ap.add_argument("-c", "--context", help="the passage, as a string")
    ap.add_argument("-f", "--context-file", help="read the passage from a text file")
    ap.add_argument("-q", "--question", help="the question (omit for interactive mode)")
    ap.add_argument("-m", "--model", default="DistilBERT (cased)",
                    help=f"one of {list(MODELS)} or any Hugging Face QA checkpoint id")
    ap.add_argument("-k", "--top-k", type=int, default=3, help="how many candidate answers to show")
    args = ap.parse_args()

    if args.context_file:
        context = open(args.context_file, encoding="utf-8").read().strip()
    elif args.context:
        context = args.context
    else:
        sys.exit("Give me a passage with -c or -f.")

    name = MODELS.get(args.model, args.model)
    print(f"[loading {name}]", file=sys.stderr)
    tok, model = load_qa(name)

    def ask(question):
        cands = answer(tok, model, question, context, top_k=args.top_k)
        print(f"\n  Answer : {cands[0]['text']}   (score {cands[0]['score']:.1f})")
        for c in cands[1:]:
            print(f"  also   : {c['text']}   (score {c['score']:.1f})")

    if args.question:
        ask(args.question)
        return
    while True:
        q = input("\nQuestion (empty to quit) > ").strip()
        if not q:
            break
        ask(q)


if __name__ == "__main__":
    main()
