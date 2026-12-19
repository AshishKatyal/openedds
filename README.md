# OpenEdDS
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25412265.svg)](https://doi.org/10.5281/zenodo.25412265)
[![tests](https://github.com/AshishKatyal/openedds/actions/workflows/tests.yml/badge.svg)](https://github.com/AshishKatyal/openedds/actions/workflows/tests.yml)

**Open talktorials for education data science and learning analytics.**

Teachers, education researchers and accreditation coordinators sit on rich data: exam answer sheets, pre/post tests,
attendance, online-platform logs, feedback. OpenEdDS teaches how to analyse it well, one question per notebook:
theory, runnable code on realistic data, a discussion of what can go wrong, and a quiz.

The format follows [TeachOpenCADD](https://github.com/volkamerlab/teachopencadd), the open talktorial platform for
computer-aided drug design, applied to education.

![Difficulty-discrimination map from T002](docs/item_map.png)

## Talktorials

| # | Talktorial | You will learn to | Open |
|---|---|---|---|
| T001 | **Educational data and student privacy** | classify identifiers, pseudonymise with a keyed hash, measure k-anonymity, suppress small cells; DPDP Act 2023 basics | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AshishKatyal/openedds/blob/main/src/openedds/talktorials/T001_data_and_privacy/talktorial.ipynb) |
| T002 | **Item analysis** | compute difficulty, discrimination, distractor statistics and Cronbach's alpha; find a wrong key and an ambiguous item | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AshishKatyal/openedds/blob/main/src/openedds/talktorials/T002_item_analysis/talktorial.ipynb) |
| T003 | **Learning gains** | compute Hake's normalised gain and normalised change, effect sizes with CIs, ANCOVA; spot attrition and regression to the mean | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AshishKatyal/openedds/blob/main/src/openedds/talktorials/T003_learning_gains/talktorial.ipynb) |
| T004 | **Early warning and fairness** | build an at-risk model, choose a threshold from mentoring capacity, run a slicing analysis and ABROCA, find and fix a biased proxy | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AshishKatyal/openedds/blob/main/src/openedds/talktorials/T004_early_warning/talktorial.ipynb) |

All data is synthetic, generated from fixed seeds, with a documented "story" (for example, which exam items are
flawed) so every learner sees the same results and no real student is exposed.

### Roadmap (contributions welcome)

| Part | Planned talktorials |
|---|---|
| Foundations | Exploring an open learning-analytics dataset (OULAD) |
| Assessment | Item response theory (Rasch and 2PL) · Bloom and CO blueprint of a question paper ([Pariksha](https://github.com/AshishKatyal/pariksha)) · CO-PO attainment ([Siddhi](https://github.com/AshishKatyal/siddhi-obe)) |
| Student voice | Analysing open-ended feedback ([Pratikriya](https://github.com/AshishKatyal/pratikriya)) · Beyond polarity: coding feedback with Fink's taxonomy |
| Teaching evaluation | Team formation and team outcomes ([Samooh](https://github.com/AshishKatyal/samooh)) · Quasi-experiments across semesters (difference-in-differences) |
| Prediction | Explainable models for feedback and risk · Knowledge tracing |

## Use

**In the browser:** click a Colab badge above. The first cell installs everything.

**On your computer:**

```bash
pip install "openedds[jupyter] @ git+https://github.com/AshishKatyal/openedds"
openedds list
openedds start my_talktorials      # copies the notebooks and opens JupyterLab
```

**The functions on their own:**

```python
from openedds import analysis as oa
items = oa.item_analysis(oa.score_responses(responses, key))   # your own exam
```

## Contribute a talktorial

OpenEdDS is meant to grow through talktorials written by students and teachers, as projects, internships or thesis
chapters. See [CONTRIBUTING.md](CONTRIBUTING.md) and start from the template in
`src/openedds/talktorials/T000_template/`.

## Cite

If you use OpenEdDS in teaching or research, please cite:

> Katyal, A. (2026). *OpenEdDS: open talktorials for education data science and learning analytics* (Version 0.1.1) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25412265

Content (notebook text and figures) is CC BY 4.0 ([LICENSE-CONTENT.md](LICENSE-CONTENT.md)); code is MIT ([LICENSE](LICENSE)).

## Part of a set of open tools for teachers

[Pratikriya](https://github.com/AshishKatyal/pratikriya) · [Siddhi](https://github.com/AshishKatyal/siddhi-obe) ·
[Samooh](https://github.com/AshishKatyal/samooh) · [Pariksha](https://github.com/AshishKatyal/pariksha) ·
[Data Detective](https://github.com/AshishKatyal/datadetective-eda) · **OpenEdDS**
