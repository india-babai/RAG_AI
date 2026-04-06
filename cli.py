"""
cli.py — Terminal chat interface (no Streamlit needed).
Use this if you can't run a browser or want a lightweight option.
Run with: python cli.py
"""

import os
import threading
from ingestor import ingest_folder
from watcher import start_watcher
from chat_engine import ask
import config


def main():
    os.makedirs(config.PAPERS_DIR, exist_ok=True)

    print("\n" + "="*60)
    print("  📚 My NotebookLM — Terminal Mode")
    print("="*60)
    print(f"  Papers folder : {os.path.abspath(config.PAPERS_DIR)}")
    print(f"  LLM provider  : {config.LLM_PROVIDER}")
    print("  Type 'exit' to quit, 'docs' to list indexed files")
    print("="*60 + "\n")

    # Ingest existing docs
    ingest_folder(config.PAPERS_DIR)

    # Start watcher in background
    start_watcher(config.PAPERS_DIR)
    print("👀 Watching papers/ folder for new documents...\n")

    history = []

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        if query.lower() == "docs":
            from ingestor import list_indexed_files
            files = list_indexed_files()
            if files:
                print("\n📄 Indexed documents:")
                for f in files:
                    print(f"   • {f}")
            else:
                print("   No documents indexed yet.")
            print()
            continue

        print("\nAssistant: ", end="", flush=True)
        answer, metadatas, _ = ask(query, history)
        print(answer)

        if metadatas:
            source_labels = []
            for m in metadatas:
                page = m.get("page")
                label = m["source"] + (f" (p.{page})" if page else "")
                source_labels.append(label)
            print(f"Sources: {', '.join(dict.fromkeys(source_labels))}")
        print()

        history.append({"user": query, "assistant": answer, "sources": metadatas})


if __name__ == "__main__":
    main()
