# Autonomous Patient Care Coordinator

A multi-agent clinical triage coordination system. Five specialised agents
operate over one shared, strongly-typed state object: a patient's free-text
description goes in, and a structured, retrieval-grounded, independently
evaluated care plan comes out.

The part worth looking at is the **evaluation loop**. The care plan is not
accepted because a language model produced it — it is accepted because a
separate evaluator agent scored it above a threshold against a fixed rubric, or
because the iteration budget ran out, in which case the system says so and
forces clinician review rather than pretending the plan passed.

> **Clinical decision support demonstration.** This is a student engineering
> project. It is not a medical device, it does not diagnose, and nothing it
> outputs should be used to make a real care decision.

---

## Architecture

```
                    ┌──────────────────────────────┐
                    │   AgentState  (Pydantic)     │
                    │   validate_assignment=True   │
                    └──────────────┬───────────────┘
                                   │ read / write
   ┌───────────────────────────────┼───────────────────────────────┐
   │                               │                               │
   ▼                               ▼                               ▼

1. PatientIntakeAgent        AugmentedPromptAgent
   free text ──► IntakeSummary { chief_complaint, symptoms, duration,
                                 relevant_history, red_flags }
   │
   ▼
2. DiagnosisSupportAgent     KnowledgeAugmentedPromptAgent ──► FAISS (top-k=3)
   ──► DiagnosisSupport { considerations[ condition, evidence, confidence ] }
   │
   ▼
3. SpecialtyRoutingAgent     AugmentedPromptAgent
   ──► RoutingDecision { assigned_specialty (5), urgency_tier (4), rationale }
   │
   ▼
┌──▼───────────────────────────────────────────────────────────────┐
│ 4. CarePlanAgent          KnowledgeAugmentedPromptAgent ─► FAISS │
│    ──► CarePlan { next_steps, assessments, monitoring,           │
│                   referral, follow_up, safety_netting }          │
│                             │                                    │
│                             ▼                                    │
│ 5. CareEvaluationAgent    EvaluationAgent — 5-criterion rubric   │
│    ──► EvaluationResult { weaknesses[], rubric[], score, passed }│
│                             │                                    │
│         score ≥ 80 ─────────┴────────► accept                    │
│         score <  80 ──► feedback ──► back to 4  (max 3 attempts) │
└──────────────────────────────────────────────────────────────────┘
```

| # | Agent | Pattern | Produces |
|---|-------|---------|----------|
| 1 | `PatientIntakeAgent` | AugmentedPrompt | `IntakeSummary` |
| 2 | `DiagnosisSupportAgent` | KnowledgeAugmented (RAG) | `DiagnosisSupport` |
| 3 | `SpecialtyRoutingAgent` | AugmentedPrompt | `RoutingDecision` |
| 4 | `CarePlanAgent` | KnowledgeAugmented (RAG) | `CarePlan` |
| 5 | `CareEvaluationAgent` | Evaluation / LLM-as-judge | `EvaluationResult` |

---

## What makes this more than a prompt chain

**Every agent boundary is a typed contract, enforced at runtime.**
`AgentState` sets `validate_assignment=True`, and each agent returns a Pydantic
model produced through OpenAI structured outputs. Specialty and urgency tier
are `Literal` types, so the model *cannot* emit a route the downstream system
does not recognise. Nothing in this project parses free text with a regex.

**The judge's findings are model work; the verdict is code.**
The evaluator identifies deficiencies and classifies each `major` or `minor`.
Everything after that — the score caps those severities imply, the total, the
pass/fail threshold — is computed in `_apply_scoring_policy`. Models are
reliable at judging a criterion and unreliable at arithmetic and at applying a
threshold consistently, so each does the part it is good at.

**Critique is generated before scores, by construction.**
`weaknesses` is declared before `rubric` in the schema, and structured outputs
are generated in schema order. The evaluator must therefore articulate what is
wrong before it emits any number. This was not a stylistic choice — see below.

**The generator and the judge share one written contract.**
`app/agents/contract.py` holds the specification the care plan is written to,
and the evaluator is given the same document and told to grade against it and
nothing else.

**Failure is reported, not hidden.** If the plan never clears the bar within
the iteration budget, the system returns the best-effort plan with
`physician_referral_required` forced to `True` and the failing score attached.

---

## Three bugs worth reading the code for

These were found by running the pipeline, not by reasoning about it. Each one
is a distinct failure mode of LLM-as-judge systems.

**1. The judge was a rubber stamp.** The first working version returned
**100/100 on every plan for every case.** The refinement loop existed but had
never once fired. Fixed by forcing the critique to be generated before the
score (schema field order), adding anchored score bands, and requiring
deficiencies to be named and attributed.

**2. The corrected judge made the gate mathematically unpassable.** The fix
capped any criterion carrying a weakness at 15/20. Since the judge now always
found something, the maximum reachable total was 5 × 15 = **75, against a pass
mark of 80**. Every plan failed, every run burned the full iteration budget.
Fixed with severity-graded caps — `major` → 12, `minor` → 17 — so a plan whose
only flaws are minor can still pass.
`test_a_plan_with_only_minor_weaknesses_can_pass` is the regression test.

**3. The judge was grading against a spec the planner was forbidden to meet.**
The `CarePlanAgent` is barred from naming medications, doses, or definitive
treatment decisions. The evaluator did not know that, and kept rejecting plans
for omitting thrombolysis criteria and drug-level actions. Scores oscillated
(60 → 75 → 65) and never converged, because the planner could not comply
without violating its own instructions. Fixed by extracting the shared
operating contract into `app/agents/contract.py`. A generator and a judge
working from different specifications do not measure quality; they measure
their disagreement.

A fourth, smaller one: on a re-evaluation the judge invented fresh objections
each round instead of checking whether its previous ones had been addressed, so
scores wandered. It is now shown its **previous feedback but never its previous
scores** — enough context to credit a fix, not enough to anchor on a number.

---

## Running it

```bash
python -m venv venv
venv\Scripts\activate            # Windows;  source venv/bin/activate on Unix
pip install -r requirements-dev.txt

copy .env.example .env           # then put your OPENAI_API_KEY in it
python -m scripts.build_embeddings
```

**CLI**

```bash
python -m app.main                        # built-in cardiac case
python -m app.main --case stroke          # cardiac | stroke | respiratory | routine
python -m app.main --input "chest pain for two days" --patient-id P042
python -m app.main --json                 # machine-readable state
```

Exit code is `0` when the plan passed evaluation and `2` when it did not, so
the pipeline can be gated in CI.

**Web UI + API**

```bash
uvicorn api.index:app --reload
```

- UI: <http://127.0.0.1:8000/>
- Swagger: <http://127.0.0.1:8000/api/docs>

**Tests**

```bash
pytest -q          # 64 tests, fully offline — no API key, no network, no cost
```

Every model and embedding call is stubbed, so the suite is free, deterministic,
and safe to run in CI.

---

## Deploying the live demo (Vercel)

The whole thing runs on Vercel's free Hobby tier: static UI on the CDN, FastAPI
as a Python serverless function.

**The constraint that shaped the design.** A serverless function has a
wall-clock limit. A full run — five agents, up to three refinement iterations,
so up to eleven sequential model calls — can exceed it. So the API exposes the
pipeline two ways:

- `POST /api/step` — **one agent per request**, state round-tripped in the body
- `POST /api/coordinate` — the whole pipeline in one request

The UI drives `/api/step`. Every HTTP request is exactly one model call, a few
seconds, comfortably inside any timeout — and as a bonus the browser can render
each agent completing in real time. The loop control still lives on the server
(`_next_step`), so the client stays a dumb renderer.

Two other things make serverless viable here:

- **Embeddings are precomputed and committed** (`app/rag/embeddings.json`), so a
  cold start builds the vector index from disk with zero API calls. The cache is
  keyed by a hash of the corpus and the model, so editing the knowledge base
  without rebuilding fails loudly instead of silently retrieving against stale
  vectors.
- **Agents are constructed lazily.** A request to `/api/health` does not build a
  FAISS index.

### Steps

1. **Push to GitHub.** Confirm `.env` is ignored — `git status` must not list
   it. The committed `.env.example` is the template.
   ```bash
   git init && git add -A && git commit -m "Autonomous Patient Care Coordinator"
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
2. **Import the repo** at [vercel.com/new](https://vercel.com/new). `vercel.json`
   configures everything; leave the build settings alone.
3. **Add the environment variable** under Settings → Environment Variables:
   `OPENAI_API_KEY`. Redeploy after adding it.
4. **Verify** `https://<your-app>.vercel.app/api/health` returns
   `"api_key_configured": true`, then open the root URL.

### Before you share the link

- **Set a spending limit** on your OpenAI account. A public URL with your key
  behind it is a public URL spending your money.
- **Optionally set `DEMO_ACCESS_CODE`** in Vercel. When set, the API requires it
  and the UI passes it from `?code=<value>`, so only people you send the full
  link to can run the pipeline.
- Input is capped at 4000 characters server-side.

### If the build fails on `faiss-cpu`

It should not, but the native wheel is the one fragile dependency. Delete the
`faiss-cpu` line from `requirements.txt` and redeploy — `app/rag/faiss_db.py`
falls back to `NumpyFlatIP`, an exact brute-force cosine search. At twelve
documents it is microseconds, and
`test_numpy_fallback_matches_faiss_exactly` asserts it returns identical
rankings and scores.

---

## Project layout

```
app/
  agents/
    base_agent.py              BaseAgent / AugmentedPrompt / KnowledgeAugmented
    contract.py                the spec shared by the planner and the judge
    intake_agent.py            1. structured intake
    diagnosis_support_agent.py 2. RAG-grounded differentials
    speciality_routing_agent.py 3. specialty + urgency
    care_plan_agent.py         4. care plan, redrafts under feedback
    care_evaluation_agent.py   5. rubric judge + scoring policy
  orchestrator/
    patient_care_orchestrator.py   the loop; run() and run_step()
  rag/
    knowledge_base.py          12-document curated triage corpus
    faiss_db.py                FAISS index, embedding cache, numpy fallback
    embeddings.json            precomputed vectors (committed)
  config.py                    models, thresholds, taxonomy
  schemas.py                   AgentState and every agent contract
  main.py                      CLI
api/index.py                   FastAPI: /step, /coordinate, /knowledge, /health
public/index.html              single-file UI, no build step
scripts/build_embeddings.py    regenerate the embedding cache
tests/                         64 offline tests
vercel.json                    static UI + Python function routing
```

## Configuration

All via environment variables, read in `app/config.py`.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | Required. |
| `CHAT_MODEL` | `gpt-4o-mini` | `gpt-4o` gives better plans at higher cost. |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Changing it invalidates the cache. |
| `EVALUATION_PASS_SCORE` | `80` | The quality gate. |
| `MAX_ITERATIONS` | `3` | Refinement budget. |
| `RETRIEVAL_TOP_K` | `3` | Documents retrieved per RAG call. |
| `DEMO_ACCESS_CODE` | unset | If set, the API requires it. |

## Limitations

- The corpus is twelve hand-written passages, not a real clinical guideline
  database. Retrieval quality is bounded by that.
- The evaluator is the same model family as the planner. Independent in prompt
  and context, but not a genuinely independent system — a known weakness of
  LLM-as-judge setups.
- Nothing is persisted. State lives in the request body for the duration of a
  run and is then gone, which is also why no patient data is stored.
- Single-turn only. There is no mechanism for a clinician to reply to the
  system and have it revise.
