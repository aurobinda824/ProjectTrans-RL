# Context budget experiment (Stage 6)

Tokenizer: `hf:Qwen/Qwen3-8B@b968826d9c46` (exact: True); Python 3.12.16; analyzer 0.1.0.dev0.
Context construction only - **no translation was performed; no quality claims.**

| repo | module | categories | budget | status | source tok | context tok | dep-interface tok | deps incl/excl | items incl/excl | partition |
|---|---|---|---:|---|---:|---:|---:|---|---|---|
| cpython_stdlib | `asyncio/tasks.py` | required | 8000 | context_budget_exceeded | 8105 | - | 0 | 0/15 | 0/- | partitioned (2 parts, max 4521 tok, 2 resolved) |
| cpython_stdlib | `asyncio/tasks.py` | required | 16000 | ok | 8105 | 15984 | 7370 | 13/2 | 37/36 | - |
| cpython_stdlib | `asyncio/tasks.py` | required | 32000 | ok | 8105 | 31979 | 23365 | 14/1 | 41/32 | - |
| cpython_stdlib | `idlelib/editor.py` | many_dependencies | 8000 | context_budget_exceeded | 15282 | - | 0 | 0/48 | 0/- | unsupported (3 parts, max 13644 tok, 1 resolved) |
| cpython_stdlib | `idlelib/editor.py` | many_dependencies | 16000 | ok | 15282 | 15996 | 365 | 4/44 | 7/166 | - |
| cpython_stdlib | `idlelib/editor.py` | many_dependencies | 32000 | ok | 15282 | 31999 | 15937 | 43/5 | 53/120 | - |
| cpython_stdlib | `lzma.py` | medium | 8000 | ok | 3002 | 7995 | 4813 | 3/0 | 15/5 | - |
| cpython_stdlib | `lzma.py` | medium | 16000 | ok | 3002 | 14645 | 11463 | 3/0 | 18/2 | - |
| cpython_stdlib | `lzma.py` | medium | 32000 | ok | 3002 | 23925 | 13443 | 3/0 | 20/0 | - |
| cpython_stdlib | `multiprocessing/context.py` | conditional_dynamic_imports | 8000 | ok | 2454 | 7995 | 4949 | 15/2 | 22/61 | - |
| cpython_stdlib | `multiprocessing/context.py` | conditional_dynamic_imports | 16000 | ok | 2454 | 15982 | 12760 | 15/2 | 37/46 | - |
| cpython_stdlib | `multiprocessing/context.py` | conditional_dynamic_imports | 32000 | ok | 2454 | 31992 | 28613 | 17/0 | 54/29 | - |
| cpython_stdlib | `pdb.py` | circular_dependencies | 8000 | context_budget_exceeded | 15446 | - | 0 | 0/21 | 0/- | unsupported (3 parts, max 12466 tok, 2 resolved) |
| cpython_stdlib | `pdb.py` | circular_dependencies | 16000 | ok | 15446 | 15991 | 0 | 0/21 | 3/90 | - |
| cpython_stdlib | `pdb.py` | circular_dependencies | 32000 | ok | 15446 | 31967 | 15949 | 20/1 | 36/57 | - |
| cpython_stdlib | `pydoc_data/topics.py` | large | 8000 | context_budget_exceeded | 116308 | - | 0 | 0/0 | 0/- | unsupported (1 parts, max 116308 tok, 1 resolved) |
| cpython_stdlib | `pydoc_data/topics.py` | large | 16000 | context_budget_exceeded | 116308 | - | 0 | 0/0 | 0/- | unsupported (1 parts, max 116308 tok, 1 resolved) |
| cpython_stdlib | `pydoc_data/topics.py` | large | 32000 | context_budget_exceeded | 116308 | - | 0 | 0/0 | 0/- | unsupported (1 parts, max 116308 tok, 1 resolved) |
| cpython_stdlib | `tkinter/commondialog.py` | small | 8000 | ok | 298 | 7867 | 7419 | 1/0 | 8/7 | - |
| cpython_stdlib | `tkinter/commondialog.py` | small | 16000 | ok | 298 | 15694 | 15246 | 1/0 | 13/2 | - |
| cpython_stdlib | `tkinter/commondialog.py` | small | 32000 | ok | 298 | 31239 | 30791 | 1/0 | 9/6 | - |
| cpython_stdlib | `tkinter/tix.py` | class_hierarchy | 8000 | context_budget_exceeded | 19113 | - | 0 | 0/3 | 0/- | unsupported (0 parts, max 0 tok, 0 resolved) |
| cpython_stdlib | `tkinter/tix.py` | class_hierarchy | 16000 | context_budget_exceeded | 19113 | - | 0 | 0/3 | 0/- | partitioned_with_unresolved (5 parts, max 4714 tok, 1 resolved) |
| cpython_stdlib | `tkinter/tix.py` | class_hierarchy | 32000 | ok | 19113 | 31794 | 12543 | 3/0 | 14/12 | - |
| cpython_stdlib | `typing.py` | required | 8000 | context_budget_exceeded | 27549 | - | 0 | 0/11 | 0/- | unsupported (0 parts, max 0 tok, 0 resolved) |
| cpython_stdlib | `typing.py` | required | 16000 | context_budget_exceeded | 27549 | - | 0 | 0/11 | 0/- | partitioned_with_unresolved (8 parts, max 4057 tok, 4 resolved) |
| cpython_stdlib | `typing.py` | required | 32000 | ok | 27549 | 31977 | 2646 | 9/2 | 29/32 | - |
| projecttrans | `projecttrans_rl/analyzer/ast_models.py` | class_hierarchy | 8000 | ok | 3514 | 7541 | 2065 | 2/0 | 20/3 | - |
| projecttrans | `projecttrans_rl/analyzer/ast_models.py` | class_hierarchy | 16000 | ok | 3514 | 7541 | 2065 | 2/0 | 20/3 | - |
| projecttrans | `projecttrans_rl/analyzer/ast_models.py` | class_hierarchy | 32000 | ok | 3514 | 7541 | 2065 | 2/0 | 20/3 | - |
| projecttrans | `projecttrans_rl/analyzer/resolver.py` | large, many_dependencies | 8000 | context_budget_exceeded | 12128 | - | 0 | 0/10 | 0/- | unsupported (3 parts, max 10617 tok, 3 resolved) |
| projecttrans | `projecttrans_rl/analyzer/resolver.py` | large, many_dependencies | 16000 | ok | 12128 | 15992 | 3490 | 9/1 | 18/7 | - |
| projecttrans | `projecttrans_rl/analyzer/resolver.py` | large, many_dependencies | 32000 | ok | 12128 | 31164 | 18021 | 10/0 | 25/0 | - |
| projecttrans | `projecttrans_rl/cli/main.py` | conditional_dynamic_imports | 8000 | ok | 6128 | 7932 | 1416 | 9/1 | 15/27 | - |
| projecttrans | `projecttrans_rl/cli/main.py` | conditional_dynamic_imports | 16000 | ok | 6128 | 15882 | 9366 | 9/1 | 20/22 | - |
| projecttrans | `projecttrans_rl/cli/main.py` | conditional_dynamic_imports | 32000 | ok | 6128 | 31903 | 25387 | 9/1 | 32/10 | - |
| projecttrans | `projecttrans_rl/context/__init__.py` | small | 8000 | ok | 269 | 7491 | 6984 | 4/0 | 17/9 | - |
| projecttrans | `projecttrans_rl/context/__init__.py` | small | 16000 | ok | 269 | 15435 | 14928 | 4/0 | 19/7 | - |
| projecttrans | `projecttrans_rl/context/__init__.py` | small | 32000 | ok | 269 | 19361 | 18213 | 4/0 | 22/4 | - |
| projecttrans | `projecttrans_rl/experiments/context_budget.py` | medium | 8000 | ok | 2953 | 7935 | 4505 | 8/1 | 15/19 | - |
| projecttrans | `projecttrans_rl/experiments/context_budget.py` | medium | 16000 | ok | 2953 | 15751 | 12321 | 9/0 | 25/9 | - |
| projecttrans | `projecttrans_rl/experiments/context_budget.py` | medium | 32000 | ok | 2953 | 31537 | 28107 | 9/0 | 31/3 | - |
