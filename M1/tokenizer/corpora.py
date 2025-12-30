import glob
from pathlib import Path
from fnmatch import fnmatch

CORPORA_DIRS = {
    "NKJP": Path("../korpus-nkjp/output"),
    "WOLNELEKTURY": Path("../korpus-wolnelektury"),
}

CORPORA_FILES = {
    "NKJP": list(CORPORA_DIRS["NKJP"].glob("*.txt")),
    "WOLNELEKTURY": list(CORPORA_DIRS["WOLNELEKTURY"].glob("*.txt")),
    "PAN_TADEUSZ": list(CORPORA_DIRS["WOLNELEKTURY"].glob("pan-tadeusz-ksiega-*.txt")),
}

# removing PAN_TADEUSZ from ALL_CORPORA to avoid duplicates (PAN_TADEUSZ is already in WOLNELEKTURY)
KEYS_WITHOUT_PAN_TADEUSZ = [key for key in CORPORA_FILES.keys() if key != "PAN_TADEUSZ"]
CORPORA_FILES["ALL"] = [
    FILE for key in KEYS_WITHOUT_PAN_TADEUSZ for FILE in CORPORA_FILES[key]
]

def get_corpus_files(corpus_name: str, glob_pattern: str = "*.txt") -> list[Path]:
    if corpus_name not in CORPORA_FILES:
        raise ValueError(f"Corpus {corpus_name} not found")

    # If this corpus has a base directory, glob from the directory (dynamic listing)
    if corpus_name in CORPORA_DIRS:
        return list(CORPORA_DIRS[corpus_name].glob(glob_pattern))

    # Otherwise it’s a derived/subset corpus (like PAN_TADEUSZ): filter the precomputed list
    return [p for p in CORPORA_FILES[corpus_name] if fnmatch(p.name, glob_pattern)]

if __name__ == "__main__":    
    print("\ncorpora (total files):")
    for corpus_name, corpus_files in CORPORA_FILES.items():
        print(f"{corpus_name}: {len(corpus_files)}")

    print("\nget_corpus_file:")
    print("nkjp *", len(get_corpus_files("NKJP", "*.txt")))
    print("nkjp krzyzacy", len(get_corpus_files("WOLNELEKTURY", "krzyzacy-*.txt")))
    print("pan tadeusz", len(get_corpus_files("PAN_TADEUSZ", "*.txt")))
    