"""Writes diagnostic copies of the official eval file into D:/pai/baseline/eval_local.
The official file is only read. Each copy changes block start positions and/or lighting, nothing else.
These are NOT the graded evaluation; they answer "where does the policy work at all?"."""
import io

SRC = "D:/pai/official/eval/toy_blocks_collection_eval.py"
OUT = "D:/pai/baseline/eval_local/"
src = io.open(SRC, encoding="utf-8").read()

EVAL_POS = {"green": "pos=(3.45, 0.82, 0.45)", "blue": "pos=(3.33, 0.82, 0.45)", "red": "pos=(3.39, 0.72, 0.45)"}
REC_POS = {"green": "pos=(3.25, 0.95, 0.45)", "blue": "pos=(3.4, 0.8, 0.45)", "red": "pos=(3.5, 0.9, 0.45)"}
EVAL_LIGHT = ("intensity_range=(2500.0, 8000.0)", "color_temperature_range=(3000.0, 6500.0)")
REC_LIGHT = ("intensity_range=(4500.0, 5500.0)", "color_temperature_range=(5300.0, 5900.0)")


def swap(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def make(name, rec_positions, rec_light):
    t = src
    if rec_positions:
        for c in EVAL_POS:
            t = swap(t, EVAL_POS[c], REC_POS[c])
        t = swap(t, '"x": (-0.03, 0.03)', '"x": (-0.05, 0.05)', 3)
        t = swap(t, '"y": (-0.03, 0.03)', '"y": (-0.05, 0.05)', 3)
    if rec_light:
        for o, n in zip(EVAL_LIGHT, REC_LIGHT):
            t = swap(t, o, n)
    t = swap(t, 'TASK_ID = "Public-ToyBlocksCollection-Eval-v0"', f'TASK_ID = "Local-ToyBlocksCollection-Diag-{name}-v0"')
    head = (f'# LOCAL DIAGNOSTIC COPY of eval/toy_blocks_collection_eval.py -- not the graded evaluation.\n'
            f'# positions: {"official recording area (+-5 cm)" if rec_positions else "public eval area (+-3 cm)"}; '
            f'lighting: {"official recording range" if rec_light else "public eval range"}.\n')
    io.open(OUT + f"diag_{name}_eval.py", "w", encoding="utf-8", newline="\n").write(head + t)
    print("wrote", OUT + f"diag_{name}_eval.py")


make("RecPos-RecLight", True, True)
make("RecPos-EvalLight", True, False)
make("EvalPos-RecLight", False, True)
