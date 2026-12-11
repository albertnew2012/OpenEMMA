# Hallucination in LLMs and VLMs (interview summary)

## The 30-second answer

> LLMs and VLMs generate text one token at a time, choosing the most *likely* continuation, not
> the most *true* one, and nothing in that loop checks the output against the evidence.
> Hallucination happens when the model can't see or doesn't know something, when its language
> prior overrides the image or the context, and when training rewarded confident answers over
> saying "I don't know". You can't eliminate it. You reduce it with better data, preference
> training and grounding with retrieval or tools, you detect it with verification and
> consistency checks, and you design systems so free text can't drive critical decisions.

---

## How hallucination happens

1. **The mechanism:** next-token prediction optimises likelihood, not truth, and there's no
   built-in fact-check.
2. **Four root causes:**
   - **Knowledge or perception gaps:** a rare or outdated fact, or a detail too small for the
     vision encoder.
   - **Language prior beats evidence:** "left lane, which is marked for…" -> "a left turn",
     even with no arrow painted.
   - **Bad training targets:** captions mentioning things not in the image; fine-tuning on facts
     the model doesn't know.
   - **Incentives to guess:** raters prefer confident answers, and accuracy-only benchmarks
     score "I don't know" like a wrong answer.
3. **Amplifiers:**
   - snowballing (the model justifies its own early mistake);
   - leading or unanswerable questions;
   - no option to abstain;
   - feeding the model its own output;
   - long answers (attention to the image fades).

---

## How to combat it

| stage | key methods |
|---|---|
| **Data and pre-training** | clean, verified captions; higher resolution; grounding data (boxes as tokens) |
| **Fine-tuning** | negative "no" examples; abstention ("I can't tell"); no detail beyond what's visible |
| **Preference training** | RLHF or DPO with faithful (chosen) vs hallucinated (rejected) pairs: RLHF-V, RLAIF-V, FactTune; RL with verifiable rewards; reward abstaining over guessing |
| **Inference** | RAG with citations; tools; Chain-of-Verification; low temperature; contrastive decoding (VCD, DoLa); constrained outputs |
| **Detection** | consistency across samples (SelfCheckGPT, semantic entropy) |
| **System design** | give the inputs the question needs; neutral prompts with an "unclear" option; don't feed unchecked outputs back; let trained heads, not free text, drive actions |
| **Measurement** | VLM: POPE, CHAIR. LLM: TruthfulQA, FActScore, SimpleQA |

---

## Likely follow-up questions

- **Does RLHF reduce or increase hallucination?** Both are possible. If raters reward
  confidence, it teaches the model to guess. It reduces hallucination when the preference pairs
  are built around factual correctness, and when abstaining is rewarded.
- **Why doesn't RAG fully solve it?** The model can still ignore or misread what was retrieved
  (a faithfulness error), and retrieval itself can miss the right document. Hence citations,
  plus checks that the answer is supported by them.
- **How do you detect it without ground truth?** Sample several times and check whether the
  answers agree, or run a verification pass with independent check questions.
- **A concrete example?** A VLM in OpenEMMA claimed the ego lane was "marked for a left turn".
  There was no arrow; the car went straight. The cause was the language prior, plus a prompt
  that offered "turn left" as an option, plus the model's own intent being fed back each frame.
