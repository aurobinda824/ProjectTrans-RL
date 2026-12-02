# Hidden evaluation material

Differential test cases used by the Stage 8 evaluator (`projecttrans evaluate --cases ...`).

* Kept **outside** every translated source tree (`examples/...`), so the analyzer, the context builder and the
  prompts never see them. They must not be added to training data.
* Cases state *inputs and what to observe*, never expected values: the expected behaviour is whatever the
  original Python project does when the case runs in the sandbox.
* Cases that cannot be mapped to C++ reliably are marked `"unsupported"` with a reason and are excluded from
  pass rates (never counted as passed).

| file | project | provenance |
|---|---|---|
| `tiny_geometry/cases.json` | `examples/tiny_geometry` | written for this repository in Stage 8 |
