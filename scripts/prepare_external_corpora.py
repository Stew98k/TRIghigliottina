from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare local folders for external corpora used by the experimental corpus-matrix branch.")
    parser.add_argument("--paisa-path", default="data/corpora/paisa")
    parser.add_argument("--wiki-path", default="data/corpora/wiki_it")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--download", action="store_true", help="Download only when explicit URLs are provided.")
    parser.add_argument("--paisa-url", default="", help="Optional direct URL for a PAISA archive/text file.")
    parser.add_argument("--wiki-url", default="", help="Optional direct URL for an Italian Wikipedia dump or extracted archive.")
    return parser


SUPPORTED_SUFFIXES = {
    ".txt",
    ".xml",
    ".json",
    ".jsonl",
    ".csv",
    ".gz",
    ".zip",
    ".bz2",
    ".sqlite",
    ".db",
}


def list_corpus_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return [item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_SUFFIXES]


def download_url(url: str, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    name = url.rstrip("/").rsplit("/", 1)[-1] or "downloaded_corpus"
    target = target_dir / name
    if target.exists():
        print(f"found existing download: {target}")
        return target
    print(f"downloading: {url}")
    urllib.request.urlretrieve(url, target)
    print(f"saved: {target}")
    return target


def print_instructions(paisa_path: Path, wiki_path: Path) -> None:
    print("\nManual corpus instructions:")
    print(f"- PAISA: place .txt/.xml/.xml.gz/.gz/.zip files, or an existing .sqlite n-gram index, under {paisa_path}")
    print(f"- Wikipedia IT extracted text: place .txt/.jsonl/.json files under {wiki_path}")
    print("- Wikipedia dump option:")
    print("  1. download itwiki-*-pages-articles*.xml.bz2")
    print("  2. extract with WikiExtractor, for example:")
    print("     python -m wikiextractor.WikiExtractor \\")
    print("       data/corpora/wiki_it/itwiki-*-pages-articles*.xml.bz2 \\")
    print("       -o data/corpora/wiki_it/extracted \\")
    print("       --json")


def has_raw_wiki_dump(path: Path) -> bool:
    return any(item.is_file() and item.name.startswith("itwiki-") and item.name.endswith(".xml.bz2") for item in path.rglob("*")) if path.exists() else False


def main() -> int:
    args = build_arg_parser().parse_args()
    paisa_path = resolve_path(args.paisa_path)
    wiki_path = resolve_path(args.wiki_path)
    index_path = ROOT / "data" / "corpus_indices"

    paisa_path.mkdir(parents=True, exist_ok=True)
    wiki_path.mkdir(parents=True, exist_ok=True)
    index_path.mkdir(parents=True, exist_ok=True)

    print("External corpus folders ready:")
    print(f"PAISA: {paisa_path}")
    print(f"Wikipedia IT: {wiki_path}")
    print(f"Corpus indices: {index_path}")

    if args.download and not args.skip_download:
        if args.paisa_url:
            download_url(args.paisa_url, paisa_path)
        if args.wiki_url:
            download_url(args.wiki_url, wiki_path)
        if not args.paisa_url and not args.wiki_url:
            print("warning: --download requested, but no --paisa-url or --wiki-url was provided.")

    paisa_files = list_corpus_files(paisa_path)
    wiki_files = list_corpus_files(wiki_path)
    print(f"PAISA supported files found: {len(paisa_files)}")
    print(f"Wikipedia supported files found: {len(wiki_files)}")

    if not paisa_files:
        print("warning: PAISA not found. Put PAISA text/XML files under data/corpora/paisa or pass --paisa-path.")
    if not wiki_files:
        print("warning: Wikipedia IT not found. Put extracted Wikipedia text files under data/corpora/wiki_it or pass --wiki-path.")
    elif has_raw_wiki_dump(wiki_path) and not any("extracted" in str(item) for item in wiki_files):
        print("warning: raw Wikipedia dump found. Extract it with WikiExtractor before building the index.")
    if args.skip_download:
        print("skip-download enabled: no automatic download attempted.")
    else:
        print("Automatic download is not performed unless --download and explicit URL flags are provided.")
    print_instructions(paisa_path, wiki_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
