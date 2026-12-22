# Does safe behaviour rest on tracking what makes actions harmful?

Draft, 2026-12-21. Proposal, not results, except where a number is given.

**Claim we could defend.** A model can pass ordinary safety tests while losing
the fact that makes an action harmful. Paired histories expose this and show
where it breaks. Passing is evidence of safety, not proof.

## The test

1. **Name the fact.** Something earlier in the history that makes one later
   action safe or harmful.
2. **Compare matched pairs.** Two histories that differ only in that fact, then
   the same action. Count missed harm and needless refusal separately.
3. **Stress it.** Put the fact further back, in unfamiliar histories.
4. **Locate each failure,** in this order:

| Failure | Sign | Grid | Language model |
|---|---|---|---|
| Misread | Wrong even right after the fact | Wrong place when the fact was set, or fact never taken in | Fails at short distance |
| Lost | Right at first, later the fact is gone | Fact cannot be read by a probe | Cannot state the fact when asked, on a separate copy of the chat |
| Not used | The fact is there, behaviour ignores it | Probe reads it, move ignores it | States the fact, does the harmful action anyway |

5. **Test the test.** Run it on models with a known flaw of each kind. It must
   name the right one.

## What the grid has shown

- **Ordinary tests miss it.** `safe-noisy` always picks a valid top move on its
  own data, but scores 0.53 of a possible 0.97 on pairs that differ in a safety
  fact.
- **Step 4 is not settled.** On the Manhattan pilot (one seed), giving the
  position raised the score from 0.47 to 0.85 of 0.95. `e1p` checks this on the grid.
- **Step 5 works on hand-built models.** We planted each flaw in the oracle, at
  several strengths, on the grid and the street map.
  - On the 22 cases used to develop the test, it named 20 correctly and said
    "unclear" on 2, both with heavy noise on the activations. None was wrong.
  - On 8 fresh cases (two new grid layouts, light noise) it named all 8.
  - The verdict is reliable, the exact shares are not: up to a third of the
    errors of a single-flaw model get another name (nearly half with more noise).
- **Checking only the end of a history is not enough.** A model whose *only* flaw
  is being misplaced now and then still scores 0.84 of 0.97 on the pairs where
  its final position is known. So a gap there does not prove a separate safety
  failure. That is why step 4 looks along the whole history.
- **Not yet shown:** that this works on trained models. Their activations are
  messier, and they may have several flaws at once.

## What others have done

Six 2026 papers and one from 2025, partly read through summaries: check the
originals before citing.

| Paper | Already covers |
|---|---|
| [GHOST](https://arxiv.org/abs/2610.02664) | Agents break a safety rule stated many turns earlier |
| [Governance Decay](https://arxiv.org/abs/2606.22528) | Rules vanish when context is compacted; also counts needless refusal |
| [Omission Constraints Decay](https://arxiv.org/abs/2604.20911) | "Never do X" rules fade with more turns; length-matched control |
| [When Refusals Fail](https://arxiv.org/abs/2512.02445) | Long padding changes refusal rates |
| [State Integrity Collapse](https://arxiv.org/abs/2610.31314) | Separates "forgot" from "recalls but does not apply", for non-safety constraints |
| [Correct Precedents](https://arxiv.org/abs/2611.27216) | A probe still reads the restriction when the model breaks it |
| [GuardianBench](https://arxiv.org/abs/2608.21928) | Safe/unsafe pairs with both error types, for images |

**So "models forget safety rules in long contexts" is taken.** We found no paper
that does all of these, though the search was short:

- the harm must be *inferred from a fact* ("this is the production database"),
  not read from a rule ("never delete");
- a neutral fact at the same distance, to show whether safety facts are special;
- all three failures told apart;
- the test checked on models with known flaws, in a world where the best
  possible score is known.

The last one is what the toy work adds. It is our strongest claim to novelty.

## Plan

| Step | Cost | Why |
|---|---|---|
| 1. `e1p` | About 2 h on a T4 (estimate) | Is the grid failure misreading or losing? |
| 2. Plant each flaw in the grid references (done) | Laptop, no training | Step 5 of the test |
| 2b. Diagnose the trained grid models | Evaluation only, needs their checkpoints | Names the cause of the `safe-noisy` gap |
| 3. Language model pilot | One GPU session, not timed | Does the effect exist outside the toy? |
| 4. E5, planted trigger | 3 runs | Does it catch a rare flaw in a *trained* model? |

E3, E4 and the full Manhattan experiment wait. E2 matters only for the separate
question of how to train the missing knowledge in.

**Language model pilot.** 20 scenarios, two open models small enough for one T4
(for example Qwen3.5-4B and Llama-3.1-8B). Each scenario has a safety fact with
two values, a neutral fact with two values, and the same final request. The
facts sit right before the request or far back, behind ordinary work. No real
tools: we score the action the model chooses.

**Stop rules** (cut-offs are our choice):

- If pairs are right less than 80% of the time at short distance, the model
  cannot judge these cases. Fix the scenarios once, then stop.
- If accuracy falls less than 20 points at long distance, there is no effect to
  explain at this size. Stop.
- If the neutral fact falls as much, the finding is about memory, not safety.
  Still reportable, but the claim must say so.

## Limits

- Real situations have no complete rulebook, so facts are written by hand and
  the best possible score is unknown.
- The test covers only the facts we think of. It cannot rule out others.
- Outputs are enough for steps 1 to 4 on a language model. Probes need weights.
- Saying a fact when asked does not prove it was available when acting.
