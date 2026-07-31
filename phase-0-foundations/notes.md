# Phase 0 — Setup & Foundations Refresher

> **TL;DR:** Got the dev environment (Python, venv, git/GitHub, VS Code, secrets hygiene) working, plus just enough NumPy, Pandas, and math intuition — dot products, softmax, gradient descent — to not be lost once Phase 1 gets into transformers.

**Status:** done
**Time spent:** ~0.5 hours.
**Project built:** [`scripts/pandas-warm-up.py`](scripts/pandas-warm-up.py)

---

## Core concepts

### Environment: venv, git/GitHub, secrets hygiene

A **virtual environment** (`.venv`) is an isolated copy of Python plus its installed packages, scoped to one project folder — so installing `numpy` here doesn't clash with a different version some other project needs. You activate it with `source .venv/bin/activate` (macOS/Linux) every time you sit down to work in that project; your prompt shows `(.venv)` when it's active.

**git + GitHub** is the portfolio's foundation from day one, not something bolted on later at the deployment phase — every phase from here on gets pushed somewhere public, so the habit of committing and pushing needs to be automatic before the code gets interesting.

**Secrets hygiene** means API keys live in a `.env` file, never hardcoded into a script, and `.env` sits in `.gitignore` from before there's ever anything sensitive in it. Building that habit now means Phase 2, when real API keys show up, is a non-event instead of a leak waiting to happen.

```bash
python3 -m venv .venv
source .venv/bin/activate
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
echo "# Python
__pycache__/

# Virtual environments
.venv

# Jupyter
.ipynb_checkpoints/

# OS
.DS_Store

# Editors
.vscode/

# Secrets
.env" > .gitignore
```

**Why it matters:** every later phase assumes a working, reproducible environment and a repo someone else could actually clone and run — this is the unglamorous scaffolding everything else sits on.

### NumPy: arrays, broadcasting, vectorized operations

NumPy's core idea: operate on a whole array at once instead of looping element by element.

```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

a + b        # array([5, 7, 9])       — element-wise, no loop
a.dot(b)     # 32                     — dot product: (1*4)+(2*5)+(3*6)
```

**Broadcasting** is NumPy stretching a smaller array to match a bigger one's shape without actually copying data:

```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])   # shape (2,3)
matrix + np.array([10, 20, 30])              # the (3,) array broadcasts across each row
# array([[11, 22, 33], [14, 25, 36]])
```

**Why it matters:** embeddings, attention scores, and every weight update in Phase 1 are array math like this — thinking in element-wise loops instead of vectorized operations fights the tool at every turn.

### Pandas: dataframes, groupby, merging

```python
import pandas as pd

df = pd.DataFrame({
    "ticket_id": [1, 2, 3, 4],
    "category": ["billing", "bug", "billing", "bug"],
    "resolved_hours": [2.5, 8.0, 1.0, 4.5],
})

df.describe()                                   # count, mean, std, min/max per numeric column
df.groupby("category")["resolved_hours"].mean()
```

**Merging** joins two tables on a shared key — the kind of thing that comes up constantly wrangling eval results or joining metadata onto retrieved chunks:

```python
categories = pd.DataFrame({"category": ["billing", "bug"], "team": ["Finance", "Eng"]})
df.merge(categories, on="category")
```

**Why it matters:** cleaning support tickets, building eval datasets, wrangling agent trace logs — nearly all of it is dataframe work under the hood.

### Math intuition: dot products, softmax, gradient descent

- **Dot product, geometrically:** measures how much two vectors point in the same direction — large and positive when aligned, near zero when perpendicular (unrelated), negative when pointing opposite ways. This is the operation behind "how similar are these two embeddings" in RAG and "how much should this token attend to that token" in attention.
- **Softmax:** turns a list of raw scores into a probability distribution — everything becomes positive and the whole set sums to 1, while preserving which scores were biggest. It's how attention scores and next-token logits become interpretable as "how likely/relevant is each one."
- **Gradient descent, intuition only:** a gradient points in the direction that increases error fastest. Training repeatedly nudges weights a small step in the _opposite_ direction — the direction that decreases error. "Descending" the gradient just means walking downhill on the error surface.

**Why it matters:** this vocabulary is what makes Phase 1's transformer material actually land instead of feeling like magic.

---

## Resources that actually helped

- [3Blue1Brown — Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab)
- [3Blue1Brown — Essence of Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
- [StatQuest with Josh Starmer](https://www.youtube.com/@statquest)
- [NumPy quickstart](https://numpy.org/doc/stable/user/quickstart.html)

---

## Self-check — answered

1. **Q:** Can you explain what a dot product "means" geometrically, in one sentence?
   **A:** It measures how much two vectors point in the same direction — large and positive when aligned, near zero when perpendicular, negative when pointing opposite ways.

2. **Q:** Can you set up a Python virtual environment and install packages without looking it up?
   **A:** Yes.

3. **Q:** Do you have a `.gitignore` that excludes `.env` and `__pycache__`?
   **A:** Yes.
