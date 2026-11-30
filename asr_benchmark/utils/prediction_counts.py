"""Counts of the outputs of a model on a test set: empty, with an uppercase letter, with a
punctuation mark. Stored in performances/*.json (key OUTPUTS_KEY) when scoring, so that the
leaderboard can be built without the predictions.

Standard library only: the leaderboard is built without the dependencies of the package."""
import re

OUTPUTS_KEY = "outputs"
SPECIAL_TOKEN = re.compile(r"<\|[^|]*\|>")
PUNCTUATION = re.compile(r"[.,?!;:]")


def output_counts(predictions):
    """predictions: {id: {"prediction": ...}}. Returns {"empty": outputs without any letter or
    digit once the special tokens <|...|> are removed, "filled": the other outputs, "uppercase":
    those with an uppercase letter, "punctuation": those with a punctuation mark}."""
    texts = [SPECIAL_TOKEN.sub("", row.get("prediction") or "") for row in predictions.values()]
    filled = [t for t in texts if any(c.isalnum() for c in t)]
    return {
        "empty": len(texts) - len(filled),
        "filled": len(filled),
        "uppercase": sum(any(c.isupper() for c in t) for t in filled),
        "punctuation": sum(bool(PUNCTUATION.search(t)) for t in filled),
    }
