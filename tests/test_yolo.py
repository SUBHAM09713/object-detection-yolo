import json

from src.plots import CLASSES, LABELS, experiments_chart


def fake_results():
    exp = {}
    for i, e in enumerate(LABELS):
        exp[e] = {"map50_95": 0.5 + i * 0.05,
                  "per_class": {c: {"map50_95": 0.4 + j * 0.1} for j, c in enumerate(CLASSES)}}
    return {"experiments": exp}


def test_chart_is_written(tmp_path):
    out = tmp_path / "chart.png"
    experiments_chart(fake_results(), out)
    assert out.exists() and out.stat().st_size > 5000


def test_experiment_labels_cover_the_run_script():
    import ast
    src = open("src/run.py").read()
    tree = ast.parse(src)
    names = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EXPERIMENTS":
            names = [k.value for k in node.value.keys]
    assert names and set(names) == set(LABELS)
