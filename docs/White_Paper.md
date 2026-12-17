# THE BUTTERFLY FRAMEWORK

## A Self-Correcting Constraint Architecture for Adaptive AI Agents

**An Open White Paper**

**Author:** Rich Sliwinski
**ORCID:** 0009-0001-6891-7531
**Published:** September 13, 2025

Released to the public domain of ideas under an open license (see [Section 9](#9-license-and-terms-of-release)).

This work was previously prepared as a confidential patent disclosure brief; the writer/inventor has elected to release it openly instead of pursuing patent protection, so that others may build on it freely.

---

## Abstract

Large language model (LLM) based conversational agents are typically deployed with static behavioral guardrails: fixed system prompts, fixed rule sets, and fixed personality configurations that do not change based on how well the agent is actually performing in practice. The Butterfly Framework is a software architecture that replaces this static model with three cooperating mechanisms that let an agent's behavioral rules and personality profile adapt continuously, in real time, based on a quality signal computed from the agent's own outputs — without retraining the underlying model and without human intervention in the loop.

This paper describes three original methods that make up the framework:

1. a **Positive Reinforcement Constraint System** that strengthens, weakens, and prunes behavioral rules based on outcome quality;
2. a **Mirror Loop with Personality Drift Correction** that periodically checks an agent's trait profile for runaway drift and pulls it back toward a stable baseline; and
3. **Quality-Gated Constraint Extraction**, an inversion of the usual machine-learning update rule in which good performance suppresses rule-learning and poor performance triggers it.

Together, these mechanisms form a closed self-correction loop that runs entirely at the orchestration layer, above the model itself, meaning it can be attached to any LLM regardless of vendor or architecture.

This document is released as an open white paper. All architectural details, algorithms, and reference implementation guidance are provided so that any developer, researcher, or organization may study, reproduce, extend, or deploy this system without restriction. The author's intent is authorship credit and public benefit, not commercial exclusivity — see [Section 9](#9-license-and-terms-of-release) for the specific license terms under which this work and its reference implementation are released.

---

## 1. Motivation and Problem Statement

Most deployed conversational AI systems rely on a system prompt or a set of static instructions that constrain the model's behavior. These constraints are set once, by a human designer, and do not change unless a person manually edits them. This creates a specific failure mode: a rule that is well-suited to one context may be poorly suited to another, and the system has no mechanism to notice this or correct itself. Over a long-running deployment, this rigidity accumulates as a gap between the system's fixed behavioral rules and the actual quality of what it is producing.

A second, related failure mode appears in systems that give an agent an evolving personality or trait profile intended to make interactions feel more natural or adaptive. Without a correction mechanism, positive feedback loops can push individual traits toward extremes — an agent that is rewarded for asking clarifying questions, for example, may drift toward asking excessive questions in contexts where they are not warranted. Offline retraining can address this over long time horizons, but it is not practical as a real-time correction inside a single deployment or conversation.

A third failure mode occurs in systems that do attempt to learn new behavioral rules from self-assessment: they tend to extract a new rule from every self-evaluation, regardless of whether the response that prompted the evaluation was actually good or bad. This produces **constraint bloat** — a growing pile of redundant, overlapping, or unnecessary rules that eventually degrades the very responses the system is trying to improve.

The Butterfly Framework addresses all three failure modes with a single integrated architecture, described in the sections that follow.

---

## 2. Architecture Overview

Butterfly sits at the orchestration layer, wrapping calls to an underlying language model rather than modifying the model itself. This is a deliberate design choice: because none of the three methods touch model weights, the framework is model-agnostic and can be layered onto any LLM backend — a locally hosted open-weight model or a hosted API model — without retraining.

The reference implementation described in this paper was built on a Python/FastAPI backend with a React/TypeScript frontend, using locally hosted open-weight models (in the original build, variants of Llama 3.1 and Qwen served through Ollama) as the underlying generation engine. [Section 10](#10-implementation-guide--building-butterfly-from-scratch) describes how to reproduce this stack from scratch, and [Section 11](#11-technical-appendix) (Appendix) generalizes the architecture so it can be adapted to other backends.

At a high level, each conversational turn flows through four stages:

1. **Generation** — the underlying LLM produces a response, conditioned on the current active constraint set and personality trait profile.
2. **Quality evaluation** — the response is scored against a small set of independent signals ([Section 3.3](#33-the-quality-signal)), producing a single quality score between 0.0 and 1.0.
3. **Constraint update (Method 1 and Method 3)** — depending on the quality score, existing constraints are reinforced or weakened, and new constraints are either extracted or suppressed.
4. **Periodic mirror loop (Method 2)** — every *N* turns, a separate self-evaluation step checks the personality trait profile for drift and applies a correction.

These four stages form a closed loop: the outputs of stage 2 feed stages 3 and 4, and the updated constraint/trait state from stages 3 and 4 conditions the next pass through stage 1. No stage requires a human in the loop, and no stage requires updating the underlying model's weights.

---

## 3. Method 1 — Positive Reinforcement Constraint System

### 3.1 Concept

Behavioral constraints — rules like "ask a clarifying question before giving financial advice" or "avoid excessive hedging" — are modeled as objects with a numeric **strength** value, rather than as fixed boolean rules that are simply on or off. Strength determines how much weight a constraint is given when conditioning a response. Constraints are strengthened when they are active during a high-quality response, weakened when they are active during a low-quality response, and automatically removed from the active rule set once their strength falls below a minimum threshold.

### 3.2 Mechanism

Each constraint tracks its own strength, along with running counts of how many times it has been associated with a success or a failure. Two operations govern how strength changes:

- `strengthen(amount = 0.1)` — increases strength, capped at a maximum of 2.0 so that no single constraint can come to dominate the active set.
- `weaken(amount = 0.05)` — decreases strength, floored at a minimum before pruning removes it.

Note the asymmetry: the default strengthening step (0.1) is twice the size of the default weakening step (0.05). This means a constraint that alternates between success and failure will trend upward in strength over time, while a constraint needs a sustained run of poor associations to be pruned. This asymmetry is a deliberate design parameter, not an incidental detail — it biases the system toward retaining constraints unless there is a consistent pattern of poor outcomes, which avoids discarding a rule on the basis of a single bad response.

After every update, constraints whose strength has fallen below 0.2 are removed from the active set entirely:

```python
self.constraints = [c for c in self.constraints if c.strength > 0.2]
```

*Pruning step: constraints that have been weakened repeatedly are dropped from the active rule set.*

### 3.3 The Quality Signal

Both Method 1 and Method 3 depend on a single shared quality score, computed by a response quality evaluator immediately after generation. In the reference implementation this score is the mean of four independent binary signals measured against the response just produced:

- `asked_questions` — whether the response appropriately sought clarification where the input was ambiguous.
- `appropriate_length` — whether the response length was proportionate to the request (neither truncated nor bloated).
- `followed_constraints` — whether the response is consistent with the currently active constraint set.
- `shows_self_awareness` — whether the response appropriately acknowledges uncertainty or limitation where relevant.

These four signals are averaged into a single `quality_score` between 0.0 and 1.0. This score is the sole input that drives both the reinforcement direction in Method 1 and the extraction gate in Method 3, which keeps the whole system anchored to one consistent definition of "quality" rather than several competing ones. Implementers adapting this framework are free to substitute their own signal set — the specific four signals above are a reference choice, not a structural requirement; the requirement is only that the evaluator reduce to a single scalar in [0, 1].

### 3.4 Why This Design Choice Matters

Framing constraint management as a reinforcement-style process at the level of the constraint objects themselves, rather than at the level of the underlying model's weights, is the core novelty of this method. It allows constraint evolution to happen instantly, per-turn, with no training step, no gradient computation, and no GPU cost beyond ordinary inference. It is, in effect, a lightweight evolutionary selection pressure applied directly to a symbolic rule set that sits above the model.

---

## 4. Method 2 — Mirror Loop with Personality Drift Correction

### 4.1 Concept

Where Method 1 governs behavioral rules, Method 2 governs the agent's personality trait profile — numeric values representing traits such as curiosity, verbosity, warmth, or formality. Left unmanaged, traits that are repeatedly reinforced by the ordinary flow of conversation can drift upward without bound, producing behavior that becomes increasingly extreme in one dimension. The mirror loop is a periodic, automatic self-check that interrupts this drift before it compounds.

### 4.2 Mechanism

The loop fires on a fixed cadence, controlled by a configurable interval (`mirror_loop_interval`, default 3), using a simple modular-arithmetic trigger evaluated after every message:

```python
mirror_loop_triggered = (
    self.message_count % self.mirror_loop_interval == 0
)
```

*The mirror loop trigger: a lightweight, stateless check that requires no additional infrastructure beyond a running message counter.*

When triggered, the loop performs a structured self-evaluation of the agent's most recent responses, then compares each active trait's current value against the running mean of all active traits. Traits are nudged toward that group mean by a configurable correction rate (15% per loop, by default), rather than toward a single fixed target value. This distinction matters: correcting toward a dynamic group mean preserves the relative differences between traits — an agent that is meant to be more curious than formal keeps that relative balance — while still preventing any individual trait from running away unchecked.

A representative adjustment inside the evaluation step looks like this:

```python
if quality_signals.get('asked_questions'):
    self.traits.adjust('curious', 0.05)
```

*A single trait nudge applied during self-evaluation, prior to the periodic mean-reversion correction.*

### 4.3 Why This Design Choice Matters

Two choices distinguish this mechanism from more conventional approaches. First, the correction happens intra-session, at fixed message intervals, rather than requiring offline retraining or an external human reviewer — this makes it deployable in a live conversation with no added latency beyond an occasional lightweight self-evaluation call. Second, the correction target is a dynamic mean computed across the agent's own current trait state, not a hardcoded baseline — this makes the correction adaptive to whatever personality configuration a given deployment has chosen, rather than pulling every deployment toward the same fixed personality.

---

## 5. Method 3 — Quality-Gated Constraint Extraction

### 5.1 Concept

Method 3 governs how new constraints enter the system in the first place. A naive learning system would extract a candidate rule from every self-evaluation the agent performs, regardless of whether the response being evaluated was actually good or bad. Over time this produces constraint bloat: an ever-growing, increasingly redundant rule set that inhibits the very responses it was meant to improve. Method 3 inverts the usual update rule to prevent this.

### 5.2 Mechanism

The gate logic is evaluated immediately after the quality score described in [Section 3.3](#33-the-quality-signal) is computed:

```python
quality_score = sum(signals.values()) / len(signals)
signals['deserves_reinforcement'] = quality_score >= 0.65

# In extract_constraints():
if quality_signals.get('deserves_reinforcement'):
    return []  # Skip extraction entirely
```

*The quality gate: high-quality responses skip constraint extraction entirely and instead route to the `strengthen()` path from Method 1.*

When the quality score meets or exceeds the threshold (0.65 by default), the response is flagged as deserving reinforcement: no new constraint is extracted, and the existing active constraints are strengthened via Method 1's mechanism instead. When the quality score falls below the threshold, the self-evaluation text is passed to a constraint extractor, which applies keyword filtering — looking for language such as *should*, *must*, *need to*, *avoid*, and *ensure* — and deduplication before adding any new candidate constraint to the active set.

### 5.3 Why This Is the Strongest Claim

Most machine-learning systems, at any scale, apply updates continuously and treat every observation as a learning opportunity. Method 3 deliberately withholds updates when performance is already good, on the theory that a system which is performing well should have its current behavior preserved and reinforced, not perturbed by the addition of new, potentially redundant rules. Learning is reserved for the cases where something has actually gone wrong. This is a counterintuitive inversion of the typical continuous-update paradigm, and it is the mechanism most likely to be genuinely novel relative to prior art in adaptive AI systems — see [Section 8](#8-related-areas-and-suggested-further-reading) for suggested prior art search areas if you intend to formalize or publish further analysis of this method.

### 5.4 How the Three Methods Interlock

It is worth being explicit about how these three methods form a single loop rather than three independent features. Method 3's gate decides, per turn, whether the system is in a "reinforce" state or a "learn" state. In the reinforce state, Method 1's `strengthen()` path runs against the currently active constraints. In the learn state, Method 1's `weaken()` path runs, and the extractor from Method 3 may add a new constraint drawn from the self-evaluation text. Independently of both, Method 2's mirror loop fires on its own fixed cadence and corrects personality trait drift, using some of the same quality signals (for example, `asked_questions`) as an input to its trait nudges. The three methods share a common quality signal and a common self-evaluation step, but operate on two distinct pieces of state — the constraint set and the trait profile — on two distinct schedules — every turn, and every *N* turns.

---

## 6. Discussion — Why This Matters Beyond One Project

The three methods described above are not tied to any particular model, vendor, or hosting arrangement. Because all three operate at the orchestration layer — reading the model's output and adjusting state that conditions the next call — they can be attached to a locally hosted open-weight model, a hosted commercial API model, or a hybrid deployment, with no access to model internals required. This is a meaningful practical advantage: it means the architecture can be adopted incrementally, layered on top of an existing deployment, without a migration or retraining project.

The author's motivation for releasing this work openly, rather than pursuing patent protection, is the belief that self-correcting behavioral architectures of this kind are broadly useful infrastructure for the field, not a narrow commercial product. Publishing the full method openly — including the specific numeric parameters, thresholds, and code excerpts — allows any developer or research group to reproduce, test, critique, and extend the work, which the author believes produces more value than exclusive control of the idea would.

---

## 7. Known Limitations and Open Questions

In the interest of intellectual honesty, several limitations and open questions are worth stating plainly rather than glossing over:

- The four-signal quality evaluator described in [Section 3.3](#33-the-quality-signal) is a reference design, not a validated psychometric instrument. Different deployments will likely need different or additional signals depending on domain.
- The specific numeric parameters given throughout this paper (0.1 / 0.05 reinforcement rates, 0.2 pruning floor, 2.0 strength cap, 0.65 extraction threshold, `mirror_loop_interval` of 3, 15% drift correction rate) were chosen during initial development and have not been subjected to formal ablation or optimization studies. They are reasonable starting points, not proven optima.
- Keyword-based constraint extraction ([Section 5.2](#52-mechanism-1)) is a simple, interpretable approach, but it is also brittle: it will miss constraints implied by free text that does not use the specific trigger keywords, and it may occasionally extract spurious constraints from text that happens to contain those keywords incidentally.
- Long-run stability of the constraint set and trait profile under sustained adversarial or out-of-distribution input has not been formally evaluated. Implementers deploying this in an adversarial context should add their own monitoring and bounds-checking beyond what is described here.
- This paper describes an architecture and reference parameters; it does not include a formal evaluation against benchmark datasets. Readers intending to build on this work for research purposes should treat the claims of "improvement" as architectural/mechanistic claims, not as benchmarked empirical results.

These limitations are noted here specifically so that anyone building on this work starts from an accurate picture of what has and has not been established, rather than overstating the maturity of the reference design.

---

## 8. Related Areas and Suggested Further Reading

This work was originally prepared for a patent prior-art search, and the search areas identified during that process remain useful pointers for anyone wanting to situate this architecture relative to existing research and prior systems:

- Adaptive constraint systems in reinforcement learning agents (RLHF, Constitutional AI, and reward-shaping approaches generally).
- Personality trait modeling in conversational AI, particularly systems with dynamic or evolving trait profiles.
- Self-correcting or self-evaluating language model architectures, including chain-of-thought self-critique and reflexion-style agents.
- Constraint pruning and forgetting mechanisms in neural and symbolic AI systems.
- Quality-gated learning systems generally, particularly any that suppress weight or rule updates when performance is already above a threshold — this is the area most directly relevant to Method 3.

Readers with a research background in any of these areas are encouraged to compare this architecture against the closest prior work they know of and to publish that comparison — that kind of independent scrutiny is exactly what an open release like this one is meant to invite.

---

## 9. License and Terms of Release

This document, and the architecture, algorithms, and code excerpts it describes, are released by the author, RJ Thomas, into the public as an open white paper. The author's intent is threefold:

1. to retain clear, documented authorship and priority of the ideas described herein;
2. to allow unrestricted study, reproduction, and extension of the work by any individual or organization; and
3. to explicitly forgo pursuit of patent protection on the methods described.

Suggested license for any accompanying reference source code: a permissive open-source license such as the MIT License or the Apache License, Version 2.0. The Apache 2.0 license is worth particular consideration because it includes an express patent grant from contributors, which provides an additional layer of protection against a downstream party attempting to patent trivial variations of this work and then asserting that patent against other users. Whichever license is chosen, the author's name and this document's original publication date should be retained in any derivative work or redistribution, consistent with the attribution terms of the chosen license.

This document does not constitute legal advice. Anyone releasing source code alongside this paper should apply the chosen license text directly to the code repository (typically as a `LICENSE` file at the repository root) and should consult independent legal counsel if there is any uncertainty about license selection or scope.

---

## 10. Implementation Guide — Building Butterfly From Scratch

This section is a practical, step-by-step guide for a developer who wants to build a working reference implementation of the framework described above. It generalizes the reference stack (Python/FastAPI backend, React/TypeScript frontend, locally hosted open-weight models served through Ollama) so it can be followed with substitute components if preferred.

### 10.1 Prerequisites

- A local machine or server capable of running an open-weight LLM (a GPU with at least 8–12GB of VRAM is recommended for 7–14B-parameter models; CPU-only inference is possible but slow), **OR** access to a hosted LLM API if you prefer not to self-host the model.
- Python 3.10+ and Node.js 18+ installed.
- Basic familiarity with REST APIs and either React or another frontend framework of choice.

### 10.2 Step 1 — Stand Up the Model Backend

If self-hosting: install Ollama (or a comparable local model server such as llama.cpp's server mode or vLLM), then pull an instruction-tuned open-weight model:

```bash
# Install Ollama, then:
ollama pull llama3.1
ollama pull qwen2.5:14b

# Verify it's serving:
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.1",
  "prompt": "Hello"
}'
```

If using a hosted API instead, this step is simply obtaining an API key from your provider of choice; the rest of the architecture is agnostic to which generation backend you use, as long as it exposes a request/response interface.

### 10.3 Step 2 — Scaffold the FastAPI Backend

```bash
mkdir butterfly-backend && cd butterfly-backend
python -m venv venv && source venv/bin/activate
pip install fastapi uvicorn pydantic httpx
touch main.py constraints.py traits.py quality.py agent.py
```

Each file corresponds to one piece of the architecture: `constraints.py` holds the `BehavioralConstraint` class from Method 1; `traits.py` holds the personality trait profile used by Method 2; `quality.py` holds the `ResponseQualityEvaluator` and `ConstraintExtractor` from Sections 3.3 and 5.2; `agent.py` holds the `ButterflyAgent` orchestration class that ties them together.

### 10.4 Step 3 — Implement the Constraint Class (Method 1)

```python
class BehavioralConstraint:
    def __init__(self, text, strength=1.0):
        self.text = text
        self.strength = strength
        self.successes = 0
        self.failures = 0

    def strengthen(self, amount: float = 0.1):
        self.strength = min(2.0, self.strength + amount)
        self.successes += 1

    def weaken(self, amount: float = 0.05):
        self.strength = max(0.1, self.strength - amount)
        self.failures += 1
```

Pruning is applied wherever the active constraint list is updated, typically as the final step after every strengthen/weaken pass:

```python
def prune_constraints(constraints, floor=0.2):
    return [c for c in constraints if c.strength > floor]
```

### 10.5 Step 4 — Implement the Quality Evaluator and Extraction Gate (Methods 1 and 3)

```python
class ResponseQualityEvaluator:
    def evaluate_quality(self, response, context):
        signals = {
            'asked_questions': self._asked_questions(response),
            'appropriate_length': self._appropriate_length(response, context),
            'followed_constraints': self._followed_constraints(response, context),
            'shows_self_awareness': self._shows_self_awareness(response),
        }
        quality_score = sum(signals.values()) / len(signals)
        signals['deserves_reinforcement'] = quality_score >= 0.65
        signals['quality_score'] = quality_score
        return signals


class ConstraintExtractor:
    TRIGGER_WORDS = ['should', 'must', 'need to', 'avoid', 'ensure']

    def extract_constraints(self, self_eval_text, quality_signals):
        if quality_signals.get('deserves_reinforcement'):
            return []  # Quality gate: skip extraction on good performance
        candidates = self._find_candidate_sentences(self_eval_text)
        return self._dedupe(candidates)
```

### 10.6 Step 5 — Implement the Trait Profile and Mirror Loop (Method 2)

```python
class TraitProfile:
    def __init__(self, traits: dict):
        self.traits = dict(traits)  # e.g. {'curious': 0.5, 'formal': 0.3, ...}

    def adjust(self, name, delta):
        self.traits[name] = max(0.0, min(1.0, self.traits.get(name, 0.5) + delta))

    def correct_drift(self, rate=0.15):
        mean = sum(self.traits.values()) / len(self.traits)
        for name, value in self.traits.items():
            self.traits[name] = value + (mean - value) * rate
```

```python
# Inside the main turn loop, after generating a response:
self.message_count += 1
mirror_loop_triggered = (self.message_count % self.mirror_loop_interval == 0)
if mirror_loop_triggered:
    self_eval = self._self_evaluate(recent_responses)
    self.trait_profile.correct_drift(rate=self.drift_correction_rate)
```

### 10.7 Step 6 — Wire It Into the Agent Orchestration Loop

The `ButterflyAgent` class ties the pieces above into the four-stage loop described in [Section 2](#2-architecture-overview): generate a response conditioned on the current active constraints and traits; evaluate its quality; update constraints via the gate; and check the mirror loop trigger. A minimal orchestration sketch:

```python
class ButterflyAgent:
    def __init__(self, model_client, mirror_loop_interval=3):
        self.model_client = model_client
        self.constraints = []
        self.traits = TraitProfile({'curious': 0.5, 'formal': 0.5, 'verbose': 0.5})
        self.evaluator = ResponseQualityEvaluator()
        self.extractor = ConstraintExtractor()
        self.mirror_loop_interval = mirror_loop_interval
        self.message_count = 0

    def turn(self, user_message, context):
        response = self.model_client.generate(user_message, self.constraints,
                                              self.traits)
        signals = self.evaluator.evaluate_quality(response, context)
        self._update_constraints(signals, response)
        self.message_count += 1
        if self.message_count % self.mirror_loop_interval == 0:
            self._mirror_loop()
        return response

    def _update_constraints(self, signals, response):
        if signals['deserves_reinforcement']:
            for c in self.constraints:
                c.strengthen()
        else:
            for c in self.constraints:
                c.weaken()
            new_rules = self.extractor.extract_constraints(response, signals)
            self.constraints.extend(BehavioralConstraint(r) for r in new_rules)
        self.constraints = prune_constraints(self.constraints)

    def _mirror_loop(self):
        self.traits.correct_drift()
```

### 10.8 Step 7 — Expose It Through FastAPI

```python
from fastapi import FastAPI

app = FastAPI()
agent = ButterflyAgent(model_client=YourModelClient())

@app.post('/chat')
def chat(payload: dict):
    response = agent.turn(payload['message'], context=payload.get('context', {}))
    return {
        'response': response,
        'active_constraints': [c.text for c in agent.constraints],
        'traits': agent.traits.traits,
    }
```

### 10.9 Step 8 — Frontend

Any frontend that can call a REST endpoint will work. The reference implementation used React with TypeScript, calling the `/chat` endpoint above and rendering the returned `active_constraints` and `traits` alongside the conversation so the framework's internal state is visible and inspectable during development — this visibility is genuinely useful for debugging constraint drift and is recommended even in a minimal build.

### 10.10 Step 9 — Tuning

Start with the reference parameters given throughout this paper (0.1/0.05 reinforcement rates, 0.2 pruning floor, 2.0 strength cap, 0.65 extraction threshold, `mirror_loop_interval` of 3, 15% drift correction rate), then adjust based on observed behavior in your own domain. If constraints are being pruned too aggressively, raise the pruning floor or lower the weaken amount. If personality traits still feel like they drift too far between corrections, lower the `mirror_loop_interval` or raise the correction rate.

---

## 11. Technical Appendix

### 11.1 Class and Method Reference

| Component | Type | Key Methods / Fields |
|---|---|---|
| `BehavioralConstraint` | Class (Method 1) | `strength`, `successes`, `failures`, `strengthen()`, `weaken()` |
| `ResponseQualityEvaluator` | Class (Methods 1 & 3) | `evaluate_quality()` → four-signal dict + `quality_score` |
| `ConstraintExtractor` | Class (Method 3) | `extract_constraints()`, `_is_valid_constraint()` |
| `TraitProfile` | Class (Method 2) | `traits` (dict), `adjust()`, `correct_drift()` |
| `ButterflyAgent` | Orchestration class | `turn()`, `_update_constraints()`, `_mirror_loop()`, `_self_evaluate()`, `mirror_loop_interval`, `message_count` |

### 11.2 Reference Parameter Table

| Parameter | Default Value | Governs |
|---|---|---|
| Reinforcement step (`strengthen`) | +0.1 | Method 1 — rate at which a constraint gains strength |
| Weakening step | −0.05 | Method 1 — rate at which a constraint loses strength |
| Maximum strength | 2.0 | Method 1 — cap preventing any one constraint from dominating |
| Pruning floor | 0.2 | Method 1 — strength below which a constraint is removed |
| `mirror_loop_interval` | 3 messages | Method 2 — cadence of the periodic self-evaluation |
| Drift correction rate | 15% per loop | Method 2 — how strongly traits are pulled toward the mean |
| Extraction threshold | 0.65 | Method 3 — quality score above which extraction is suppressed |
| Extraction trigger keywords | should, must, need to, avoid, ensure | Method 3 — keyword filter used by the constraint extractor |

### 11.3 Original Quality-Signal Definitions

For reference, the four signals used in the initial implementation, as described in the original invention disclosure brief:

- `asked_questions` — boolean signal for whether clarification was sought when the input was ambiguous.
- `appropriate_length` — boolean signal for whether response length was proportionate to the request.
- `followed_constraints` — boolean signal for consistency with the active constraint set at generation time.
- `shows_self_awareness` — boolean signal for appropriate acknowledgment of uncertainty or limitation.

### 11.4 Provenance Note

The material in this appendix, and the method descriptions in Sections 3–5, are derived from an invention disclosure brief originally prepared on May 1, 2026 for a formal patent prior-art search and patentability assessment ("Butterfly AI Framework — Three Novel Software Methods"). That brief was originally marked attorney-client privileged and confidential in anticipation of a possible patent filing. The inventor, RJ Thomas, subsequently elected not to pursue patent protection and instead authorized this open publication so that the underlying methods could be studied and used freely. No claim of patent pendency or patent protection is made or implied by this document or by the prior brief; readers should treat the ideas herein as unpatented and openly published as of the date on the title page.
