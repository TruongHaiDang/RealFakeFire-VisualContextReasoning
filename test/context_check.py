"""Paired caption diagnostics only. Keep separate from training and model selection."""

from pathlib import Path
import sys
import json
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.features import Features, STORE, ROOT, save
from modules.classifiers import predict

# Each pair shares a source. Correctly resolving both is the unit of success.
PAIRS = {
    "display": [
        (
            "A flame burns at the mouth of a glassblowing furnace.",
            "A museum touchscreen shows a flame at the mouth of a glassblowing furnace.",
        ),
        (
            "A flame rises from a laboratory spirit burner beside a display.",
            "A display shows a flame rising from a laboratory spirit burner.",
        ),
        (
            "A flaming hoop stands in front of a large digital scoreboard.",
            "A flaming hoop appears in the replay on a digital scoreboard.",
        ),
    ],
    "print": [
        (
            "A flame is consuming the corner of a postcard.",
            "A postcard depicts a flame in the corner.",
        ),
        (
            "A flame is burning through a train station map.",
            "A flame icon marks a location on the train station map.",
        ),
        (
            "A flag is burning along its lower edge.",
            "A flag has a flame motif along its lower edge.",
        ),
    ],
    "projection": [
        (
            "A flame from a ceremonial brazier lights the stone steps.",
            "A projection of a burning brazier covers the stone steps.",
        ),
        (
            "The flame is coming from a projector housing.",
            "A projector casts an image of a flame on a white surface.",
        ),
        (
            "A flame rises from a bonfire in front of a castle.",
            "A light show projects flames onto the castle facade.",
        ),
    ],
    "effects": [
        (
            "A flame burns at the tip of a wooden staff.",
            "Orange fabric and a fan simulate a flame at the tip of a staff.",
        ),
        (
            "Flames are rising from an orchestra pit.",
            "A hologram of flames floats above the orchestra pit.",
        ),
        (
            "A flame is burning behind the glass of a kiln.",
            "A strip of flickering lights imitates a flame behind glass.",
        ),
    ],
}


def main():
    run = json.loads((STORE / "latest.json").read_text())["run"]
    model = joblib.load(STORE / run / "pipeline.joblib")
    f = Features("cpu", visual=False)
    if f.encoder_config() != model["config"]["encoder"]:
        raise ValueError("Encoder mismatch")
    report = {}
    for group, pairs in PAIRS.items():
        texts = [text for pair in pairs for text in pair]
        vectors = f.encode_batch(texts)
        labels = [p for p, _ in predict(model, [dict(vector=v) for v in vectors])]
        expected = ["REAL", "FAKE"] * len(pairs)
        correct = [a == b for a, b in zip(labels, expected)]
        report[group] = dict(
            correct=sum(correct),
            total=len(labels),
            both_correct=sum(a and b for a, b in zip(correct[::2], correct[1::2])),
            rows=[
                dict(text=t, expected=e, prediction=p)
                for t, e, p in zip(texts, expected, labels)
            ],
        )
        print(
            group,
            sum(correct),
            len(labels),
            "pairs",
            report[group]["both_correct"],
            len(pairs),
        )
    save(ROOT / "reports/experiments/a_caption" / run / "context_check.json", report)


if __name__ == "__main__":
    main()
