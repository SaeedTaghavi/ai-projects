"""
04-running-a-benchmark/08-evaluate.py

Motivation
----------
Stage two of a benchmark run. Reads the answers saved by 07-generate.py and
judges each one twice: by running the hidden HumanEval tests, and by checking
the code with Pyright. This stage executes model-written code, so it is meant
to run inside a container without network access.

What it measures
----------------
Per problem: the test outcome (passed, timeout, or the name of the exception
that stopped the program) and the Pyright errors. Over all problems: a two by
two table of "tests passed or failed" against "Pyright clean or error".

Usage
-----
    python 08-evaluate.py runs/qwen-7b --allow-exec
"""

import ast
import collections
import json
import pathlib
import subprocess
import sys

PYRIGHT_CONFIG = {"typeCheckingMode": "standard", "reportRedeclaration": "none"}


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def find_function(source: str, name: str) -> ast.FunctionDef | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def run_tests(program: pathlib.Path) -> str:
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(program.resolve())],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
            cwd=program.parent,
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    if completed.returncode == 0:
        return "passed"
    lines = completed.stderr.strip().splitlines()
    return lines[-1].split(":")[0] if lines else "unknown"


def run_pyright(folder: pathlib.Path) -> dict[str, list[dict]]:
    config = folder / "pyrightconfig.json"
    config.write_text(json.dumps(PYRIGHT_CONFIG, indent=2), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-m", "pyright", "--outputjson", "-p", str(folder)],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if not completed.stdout.strip():
        sys.exit("Pyright printed nothing. Its error output was:\n" + completed.stderr)
    report = json.loads(completed.stdout)
    errors = collections.defaultdict(list)
    for diagnostic in report["generalDiagnostics"]:
        if diagnostic["severity"] == "error" and diagnostic.get("rule"):
            errors[pathlib.Path(diagnostic["file"]).stem].append(
                {
                    "rule": diagnostic["rule"],
                    "line": diagnostic["range"]["start"]["line"] + 1,
                    "message": diagnostic["message"].splitlines()[0],
                }
            )
    return errors


def main() -> None:
    if "--allow-exec" not in sys.argv:
        sys.exit("This stage runs model-written code. Pass --allow-exec to confirm.")
    run_dir = pathlib.Path(sys.argv[1])
    problems = {p["task_id"]: p for p in read_jsonl(pathlib.Path("HumanEval.jsonl"))}
    samples = read_jsonl(run_dir / "samples.jsonl")

    candidates = run_dir / "candidates"
    programs = run_dir / "programs"
    candidates.mkdir(exist_ok=True)
    programs.mkdir(exist_ok=True)

    results = []
    for sample in samples:     #one file per answer
        problem = problems[sample["task_id"]]
        entry_point = problem["entry_point"]
        reference = find_function(problem["prompt"], entry_point)
        lines = problem["prompt"].splitlines(keepends=True)
        header = "".join(lines[: reference.lineno - 1])

        stem = sample["task_id"].replace("/", "_")
        candidate = header + sample["code"]
        (candidates / f"{stem}.py").write_text(candidate, encoding="utf-8")
        program = programs / f"{stem}.py"
        program.write_text(
            f"{candidate}\n\n{problem['test']}\n\ncheck({entry_point})\n",
            encoding="utf-8",
        )

        if find_function(candidate, entry_point) is None:
            outcome = "no function"
        else:
            outcome = run_tests(program)
        results.append({"task_id": sample["task_id"], "stem": stem, "outcome": outcome})
        print(f"{sample['task_id']}: {outcome}")

    pyright_errors = run_pyright(candidates)
    table = collections.Counter()
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as handle:
        for result in results:
            result["pyright_errors"] = pyright_errors.get(result.pop("stem"), [])
            passed = result["outcome"] == "passed"
            table[(passed, bool(result["pyright_errors"]))] += 1
            handle.write(json.dumps(result) + "\n")

    passed_total = table[(True, False)] + table[(True, True)]
    print(f"\nModel: {samples[0]['model']}")
    print(f"Tests passed: {passed_total} of {len(results)}")
    print(f"\n{'':14s}{'Pyright clean':>15s}{'Pyright error':>15s}")
    print(f"{'tests passed':14s}{table[(True, False)]:15d}{table[(True, True)]:15d}")
    print(f"{'tests failed':14s}{table[(False, False)]:15d}{table[(False, True)]:15d}")

    print("\nFailures by outcome:")
    outcomes = collections.Counter(r["outcome"] for r in results)
    for outcome, count in outcomes.most_common():
        if outcome != "passed":
            print(f"  {outcome:20s}{count:4d}")


if __name__ == "__main__":
    main()
