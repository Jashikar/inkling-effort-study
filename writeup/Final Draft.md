# I tested every thinking-effort setting on Inkling 2 Small. Medium is enough for most things.

When Thinking Machines released Inkling 2 Small on November 5, every benchmark
score they published was at one setting: effort 0.99, which OpenRouter calls
"xhigh". But OpenRouter gives you five settings (minimal, low, medium, high,
xhigh), and nobody had said what you lose by picking a lower one. Higher effort
means more thinking, which means more tokens, more waiting and more money. So I
wanted a simple answer: for a given kind of task, what's the lowest setting I
can get away with?

I ran four benchmarks at all five settings, about 4,580 graded answers in total,
for roughly $20 of API credit.

## The short answer

| Task | Use | Accuracy vs xhigh | Cost per 1,000 correct answers | Median time |
|---|---|---|---|---|
| Instruction following (IFEval) | **minimal** | 97.0% vs 97.5% | $0.36 vs $0.71 | 4.7 s vs 8.5 s |
| Graduate science (GPQA Diamond) | **medium** | 92.2% vs 91.7% | $3.61 vs $5.30 | 17.0 s vs 22.5 s |
| Competition math (AIME 2026) | **medium** | 99.2% vs 98.3% | $5.81 vs $6.87 | 27.0 s vs 30.2 s |
| Coding (LiveCodeBench) | **high** | 89.5% vs 88.0% | $10.22 vs $10.61 | 22.2 s vs 23.9 s |

"Use" means the lowest setting that keeps at least 95% of xhigh's accuracy. I
wrote that rule down before collecting any data, and I judged it on the lower
end of the confidence interval, not the point estimate, so one lucky run
couldn't pass it.

xhigh didn't give a measurable gain over the recommended setting on any of the
four benchmarks. I'm not saying xhigh is worse. The differences at the top are
within noise. It just isn't buying you anything.

![Accuracy against output tokens](../figures/fig1_accuracy_vs_tokens.png)

## Coding is where effort actually matters, but only on hard problems

LiveCodeBench labels its problems easy, medium and hard, so I split the coding
results that way (also decided in advance). Easy problems were solved 100% of
the time even at minimal. Hard problems went from 62% at minimal to 79% at
high. That's the one place in the whole study where turning effort up clearly
paid off. Even there, xhigh (76%) didn't beat high.

![LiveCodeBench by difficulty](../figures/fig4_lcb_difficulty.png)

## Why low effort fails

The numbers tell you *that* low effort loses accuracy on science and math. I
wanted to know *why*, so I read 26 failures by hand. Each one is a question that
xhigh got right but minimal or low got wrong, picked at random. They cover 18
different questions (one GPQA question showed up four times). For each, I
compared the low-effort reasoning with the xhigh reasoning and wrote down where
they split.

| What went wrong | Cases | Benchmark |
|---|---|---|
| Ignored a detail that was in the question | 7 | GPQA |
| Stopped exploring too early, didn't check the alternative | 4 | GPQA |
| Small slip in a structure, on the right overall path | 3 | GPQA |
| Talked itself out of a correct answer | 1 | GPQA |
| Followed a wrong line of reasoning from the start | 1 | GPQA |
| Right method, slip while carrying it out | 8 | AIME |
| Ran out of token budget | 2 | AIME |

The surprising part for me was how similar the two efforts usually looked. In
most cases both started with the same reasoning, and often both even
understood the problem correctly. The low-effort answer went wrong somewhere
specific:

- **On science questions, it skipped details.** In one chemistry question both
  efforts worked out what caused the product to form, but low effort didn't take
  the quantities of the reagents into account, and xhigh did. In an astronomy
  question both used the right formula, but low effort seems to have missed that
  the telescope was 8 m, and it counted one star too many. In another, both
  realised there would be no green signal; low effort stopped there, while xhigh
  went on to check whether there would be a red one, and there was.
- **On math, it picked the right method and then slipped.** In almost every AIME
  case both efforts understood the problem the same way. The mistake was a
  missed multiplication in one case of a permutation count, a wrong boundary
  that dropped a single number, or an edge case in finding a maximum. The
  reasoning was fine. The calculation wasn't.
- **Once, it changed a right answer to a wrong one.** Both efforts reached the
  correct answer first. Low effort then went back, reconsidered something it had
  derived earlier, changed its formula and ended up wrong. xhigh stuck with it.

So, at least on these benchmarks, extra effort mostly seems to buy *checking*:
reading the question again, trying the other branch, redoing the arithmetic.
It's less about finding a different idea.

Two things didn't fit the simple story of "low effort just thinks less":

- **Low effort doesn't always think less.** In a few cases the low-effort answer
  used about as many reasoning tokens as xhigh. In one GPQA case minimal used
  *more* (21,500 tokens against 19,500 and 13,500 for the two xhigh answers) and
  still got it wrong. My reading is that the setting caps how much the model
  may think rather than fixing how much it does.
- **The two "ran out of budget" cases were on a problem that's hard at every
  setting.** Both low-effort answers used all 131,072 tokens and were still
  working. On the same problem, xhigh also ran out in 2 of its 4 tries. The xhigh
  answer I compared against just happened to be one that finished.

## A few other things I found

- **You can't turn thinking off.** OpenRouter lists a sixth setting, `none`, but
  every one of the eight providers serving this model rejects it with
  "Reasoning is mandatory for this endpoint". So in practice there are five.
- **Almost all of the extra cost is hidden reasoning.** From minimal to xhigh,
  reasoning tokens went up 3 to 9 times, while the visible answer stayed about
  the same length.
- **The model thinks longer on harder questions,** and more so at higher
  effort. On GPQA the rank correlation between how hard a question is and how
  many reasoning tokens it got rises from +0.3 at minimal to about +0.5 at
  medium and above.
- **Higher effort is more consistent.** When I asked the same question twice at
  the same setting, the answers agreed 89% of the time at minimal and 97% at
  xhigh on GPQA, and 85% vs 98% on AIME.
- **Asking several times didn't beat thinking once.** On AIME, taking the
  majority answer of four low-effort tries got all 30 problems right, but cost
  2.6 times one xhigh answer. A single medium answer got 99.2% for less money.
- **Higher effort loses some questions too,** as an earlier study found for
  the previous Inkling model ([arXiv 2610.34491](https://arxiv.org/abs/2610.34491)).
  On GPQA, going from minimal to xhigh lost 7 questions and gained 21. Up to the
  recommended setting the trade is clearly positive. Above it, it's roughly even.

## How I ran it

- Inkling 2 Small through OpenRouter, pinned to one provider
  (`primeintellect/fp4`, a 4-bit quantized deployment) with fallbacks off, at
  temperature 1.0 like the lab's own evaluations, with up to 131,072 output
  tokens.
- GPQA Diamond (198 questions, 2 tries per setting), AIME 2026 (30 problems,
  4 tries), 200 IFEval prompts (1 try) and the 100 newest LiveCodeBench problems
  (2 tries). The coding answers were run against the hidden tests with the
  official grader, inside a locked-down Docker container.
- An answer that got cut off at the token limit counts as wrong.
- Confidence intervals come from resampling whole questions, with the same
  questions used for every setting.
- I wrote the main rules and the extra measurements down before collecting the
  data, saved every raw response before scoring it, and mixed the order of
  requests so all five settings ran side by side over time.

## Limitations

- **The model may have seen some of these problems.** AIME 2026 is from
  February, and the newest public LiveCodeBench problems are from early 2025.
  The model's training cutoff isn't published. Every setting faced the same
  problems, so the comparison between settings should still hold, but the
  absolute scores might be higher than on truly new problems.
- **One provider, one quantization.** A full-precision deployment or another
  provider could score differently.
- **The token limit.** 15 GPQA and AIME answers (0.6%) and 24 LiveCodeBench
  answers (2.4%) hit the 131k limit. As a check after the fact, I counted every
  one of them as correct, and none of the conclusions above changed.
- **Some groups are small.** AIME has 30 problems and the easy and medium coding
  groups have 23 and 31, so those intervals are wide.
- **Code timing.** I graded code on one laptop. The comparison between settings
  is fair, but absolute pass rates could differ a little on other hardware.

Everything is reproducible, including the code, the analysis rules and the
figures: [github.com/Jashikar/inkling-effort-study](https://github.com/Jashikar/inkling-effort-study).
