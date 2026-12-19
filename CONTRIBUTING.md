# Contributing a talktorial

OpenEdDS grows through talktorials written by students, teachers and researchers. A talktorial is a good minor
project, internship or thesis chapter: one question, answered carefully with data, in a notebook others can learn from.

## Before you start

1. Open an issue titled **"Talktorial proposal: <your question>"** with: the question, who it helps, the data you
   will use, and three references. Check the roadmap in the README to avoid duplicates.
2. Wait for a maintainer to agree the scope. Each talktorial should take a reader 45–90 minutes.

## Writing it

1. Copy `src/openedds/talktorials/T000_template/` to `T0XX_short_name/` (the number is assigned in the issue).
2. Keep the template's sections: **Aim → Contents → References → Theory → Practical → Discussion → Quiz**.
3. Data:
   - Prefer a **synthetic generator** in `src/openedds/datasets.py`, with a fixed seed and a docstring describing the
     story built into the data. Add a test in `tests/test_analysis.py` that checks the story holds.
   - Or download an **openly licensed** dataset inside the notebook, and state its licence.
   - **Never commit real student data**, even "anonymised".
4. Reusable functions go in `src/openedds/analysis.py`, short and readable, with a docstring and a test.
5. Every reference must be real and checkable (DOI or publisher page). Do not cite what you have not read.
6. Run the notebook top to bottom (`Kernel → Restart & Run All`) and commit it **with outputs**, so it reads well on GitHub.

## Checks before a pull request

```bash
pip install -e ".[dev]"
pytest -q                 # runs the unit tests and every notebook
```

## Review

A maintainer reviews for correctness, clarity, data ethics and reproducibility. Authors are named at the top of the
talktorial they wrote.
