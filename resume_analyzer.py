
from pathlib import Path
import pymupdf
import re
import re


def clean_text(text):
    """Clean extracted resume text."""

    # Remove extra spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove page number lines
    text = re.sub(
        r"(?im)^\s*page\s+\d+(\s+of\s+\d+)?\s*$",
        "",
        text
    )

    # Remove repeated blank lines
    text = re.sub(r"\n\s*\n+", "\n", text)

    return text.strip()


def read_resume(path):
    """Read PDF or TXT resume and return cleaned text."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        with pymupdf.open(path) as doc:
            text = "\n".join(page.get_text() for page in doc)

        if not text.strip():
            raise ValueError(
                "Error - no text found (scanned or empty PDF)"
            )

    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8")

        if not text.strip():
            raise ValueError("Error - empty text file")

    else:
        raise ValueError("Unsupported file format. Use PDF or TXT.")

    text = clean_text(text)

    if not text:
        raise ValueError("Error - no readable text after cleaning")

    return text


def count_tokens(text):
    """Estimate token count using whitespace-separated words."""
    return len(text.split())


def main():
    resume_folder = Path("resumes")

    print("\n===== AI RESUME ANALYZER =====\n")

    for path in sorted(resume_folder.iterdir()):

        if path.suffix.lower() not in [".pdf", ".txt"]:
            continue

        try:
            text = read_resume(path)

            characters = len(text)
            tokens = count_tokens(text)

            print(
                f"{path.name}: "
                f"{characters} characters, "
                f"{tokens} tokens"
            )

        except (ValueError, FileNotFoundError) as error:
            print(f"{path.name}: {error}")
if __name__ == "__main__":
    main()
