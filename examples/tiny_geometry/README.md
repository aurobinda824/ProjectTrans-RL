# tiny_geometry (Stage 7 sample project)

A deliberately small, multi-file Python 3 package used to exercise the
Stage 7 baseline translation pipeline end to end.

* **Provenance:** written for this repository (ProjectTrans-RL) in Stage 7;
  contains no third-party code. Same license/terms as the repository.
* **Purpose:** pipeline smoke tests (mock provider) and the first Kaggle
  Qwen3-8B baseline run. It is **not** a benchmark and is not part of any
  train/validation/test split (Stage 9).
* **Tests:** intentionally none inside this source tree. Hidden evaluation
  tests for differential testing belong outside the translated source and
  outside prompts (Stage 8/9).

Structure (dependency order: `vector` → `shapes` → `stats`, `__init__`):

| module | exercises |
|---|---|
| `geometry/vector.py` | frozen dataclass, operator overloading, `math`, `__repr__` |
| `geometry/shapes.py` | ABC + subclasses, `@property`, `ValueError`, cross-module import |
| `geometry/stats.py`  | `Optional` return, generator function, `sorted(key=...)`, imports from two modules |
| `geometry/__init__.py` | package re-exports, `__all__` |
