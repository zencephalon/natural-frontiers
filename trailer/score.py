"""Write the trailer score's composition plan: 96 bpm, so a bar is 2.5 s and 24 bars are 60 s.

    python3 trailer/score.py > plan.json
    ~/prj/genai-toolkit/tools/make.py music --plan plan.json -n 3 -o score.mp3
"""
import json

HALL = ["epic grand strategy game trailer music", "live acoustic orchestra", "concert hall acoustics", "instrumental", "D minor", "96 bpm", "strict steady tempo"]
NO = ["vocals", "choir", "lyrics", "synth", "electronic", "edm", "dubstep braam", "guitar", "drum kit", "pop"]


def part(label, text, secs, styles, no=()):
    lines = "\n".join(f"{{{t.strip()}}}" for t in text.split("; "))  # the model takes 200 characters a line
    assert all(len(t) <= 200 for t in lines.split("\n")), label
    return {"text": f"[{label}]\n{lines}", "duration_ms": int(secs * 1000), "positive_styles": styles,
            "negative_styles": NO + list(no), "context_adherence": "high"}


chunks = [
    part("First drop", "opens at once with a single deep timpani and low string hit; then a hushed cello ostinato in steady eighth notes "
         "flows like water, harp ripples spreading, a lone French horn calls a noble four-note theme, growing bar by bar", 12.5,
         HALL + ["immediate opening hit", "flowing cello ostinato", "harp", "solo French horn", "wonder", "building"], ["slow fade in"]),
    part("Swell", "violins and full horns lift the four-note theme, a rising crescendo with a snare roll that lands on the next downbeat", 5,
         ["soaring strings", "crescendo", "horns", "snare roll", "anticipation"]),
    part("March", "the downbeat lands: marching snare and frame drums, driving spiccato low strings, horns and trombones state the theme "
         "boldly, one clear accent on every bar line, confident and propulsive", 17.5,
         ["driving spiccato strings", "military snare", "frame drums", "bold brass theme", "accent on each downbeat", "propulsive"]),
    part("War", "full orchestra at its height: pounding timpani and taiko, slashing violins, trumpets high over the theme, "
         "more intense every bar, ending on one massive unison hit that stops dead", 15,
         ["climax", "pounding timpani", "taiko", "slashing violins", "blazing trumpets", "relentless", "sudden stop"], ["fade out"]),
    part("Title", "after a breath of silence, one enormous warm D major chord for full brass and strings; the solo French horn answers with the "
         "four-note theme over harp and soft strings, a last quiet timpani note, natural ring-out", 10,
         ["triumphant D major resolution", "majestic brass chord", "solo French horn", "harp", "final cadence", "natural decay"], ["abrupt ending"]),
]
del chunks[0]["context_adherence"]
assert sum(c["duration_ms"] for c in chunks) == 60_000
print(json.dumps({"chunks": chunks}, indent=1))
