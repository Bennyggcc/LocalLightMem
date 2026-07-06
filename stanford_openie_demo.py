import subprocess
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


CORENLP_VERSION = "4.5.10"
CORENLP_URL = (
    "https://downloads.cs.stanford.edu/nlp/software/"
    f"stanford-corenlp-{CORENLP_VERSION}.zip"
)
WORKDIR = Path("stanford_openie_runtime")

TEXT = (
    "I actually redeemed a $5 coupon on coffee creamer last Sunday. "
)


def prepare_corenlp() -> Path:
    """Download and extract Stanford CoreNLP if it is not already available."""
    WORKDIR.mkdir(exist_ok=True)

    zip_path = WORKDIR / f"stanford-corenlp-{CORENLP_VERSION}.zip"
    corenlp_dir = WORKDIR / f"stanford-corenlp-{CORENLP_VERSION}"

    if not zip_path.exists():
        print("Downloading Stanford CoreNLP...")
        urlretrieve(CORENLP_URL, zip_path)

    if not corenlp_dir.exists():
        print("Extracting Stanford CoreNLP...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(WORKDIR)

    return corenlp_dir


def run_openie(corenlp_dir: Path, text: str) -> str:
    input_path = corenlp_dir / "input.txt"
    input_path.write_text(text.strip() + "\n", encoding="utf-8")

    result = subprocess.run(
        [
            "java",
            "-mx2g",
            "-cp",
            "*",
            "edu.stanford.nlp.naturalli.OpenIE",
            input_path.name,
        ],
        cwd=corenlp_dir,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Stanford OpenIE failed:\n{result.stderr}")

    return result.stdout


def print_triples(openie_output: str) -> None:
    for line in openie_output.splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue

        confidence, subject, relation, obj = parts[:4]
        print(f"{confidence}\t{subject}\t{relation}\t{obj}")


def main() -> None:
    corenlp_dir = prepare_corenlp()
    output = run_openie(corenlp_dir, TEXT)

    print("Input text:")
    print(TEXT)
    print("\nOpenIE triples:")
    print_triples(output)


if __name__ == "__main__":
    main()