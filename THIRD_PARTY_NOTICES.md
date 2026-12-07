# Reference sources and attribution

`references.lock.json` records each original URL and the reviewed checkout commit.
Fetch the reference checkouts with `scripts/fetch_reference_sources.py`. Each
checkout retains its own metadata and notices.

- EMERGE-Policy: execution runtime, tools, sub-agents and LIBERO runners. The pinned checkout and `migration/EMERGE-Policy-local.patch` reproduce the runtime changes used by this project. See the upstream checkout for its license declarations.
- OpenJev-RLCD: `src/emerge_jev/jevlocal/objectives.py` adapts the per-rationale, mixture and leave-one-out estimators from `openjev_rlcd/estimators.py`, reviewed at commit `22db40ad3333f5cf0bc5139097da70e0f8c05018`. Soft targets, coefficient scaling and local training plumbing are added here. Full MIT notice follows.
- JevAgentHarness: typed decisions, thresholds, active/shadow division and System-One wire contract were reviewed in `research/src/jevharness/decision/jev.py`, `research/src/jevharness/harness/agent.py` and the top-level proxy. Its LICENSE remains in the checkout. Its coding-agent benchmark results are not results of this embodied implementation.
- JevHarness: observation/task ownership, explicit question/criteria nodes and frozen execution strategy informed the new harness. `auto_jev/runtime.py`, `spec.py` and `providers.py` remain reference code. Its root has no standalone LICENSE in this reviewed commit; no source is copied into this distribution.

Benchmark resources are separately pinned in `configs/benchmarks.lock.json`:
LIBERO (Lifelong-Robot-Learning), LIBERO-Plus (sylvestf), LIBERO-PRO
(Zxy-MLlab), Sylvest/LIBERO-plus assets, zhouxueyang/LIBERO-Pro evaluation
data, and EMERGE-Policy/imagemagick_env. Their checkouts and dataset metadata
retain the upstream attribution. Benchmark code and assets are not packaged
into the emerge-jev Python distribution. The Plus asset card declares MIT;
the Pro evaluation dataset card declares CC-BY-4.0. Locally generated Pro
Environment states are explicitly identified in their generation manifest.

## OpenJev-RLCD MIT notice

MIT License

Copyright (c) 2026 Zhimin Gao and Pichao Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
