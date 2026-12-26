# Plan: Fishon distill

Turns `to-do.md` into an order of work with decision points. The to-do stays the checklist; this file says why each step comes where it does, when to stop, and which Claude model to use.

## Which Claude model to use

**Claude Opus 5.6 (`claude-opus-5-6`)** in Claude Code for this project. Switch with `/model`, ideally in a new session for each step.

Why Opus 5.6: the risky parts of this project are bugs that don't crash. They give a model that trains fine and scores badly, or scores well for the wrong reason:
- loss counted on the prompt as well as the reply
- the chat template in training differing from the one llama.cpp applies on the phone
- OpenMantra lines leaking into the training data
- `common/prompt.py` drifting from `Translator.kt`
- the C++ chat-template change in step 6, if it's needed

That needs careful reading of code across Python, Hugging Face and llama.cpp, which is where Opus 5.6 is worth it ($4 in / $20 out per million tokens, the same price as Opus 5.5).

| Step | Task | Model | Effort |
|---|---|---|---|
| 0 | Set the pass mark | You | - |
| 0 | `scoring/compare.py` (bootstrap) | Opus 5.6 | medium |
| 1 | Time the app on the phone (done) | You | - |
| 2 | Install, run `score.py`, record results | Sonnet 5.6 | medium |
| 2 | `scoring/side_by_side.py` | Sonnet 5.6 | medium |
| 2 | Fix the C++ chat template, if CAT won't load | Opus 5.6 | high |
| 3 | Summarise the teacher's licence (you decide) | Opus 5.6 | medium |
| 3 | Score the teacher | Sonnet 5.6 | medium |
| 4 | Summarise Sato's terms and the other data licences (you decide) | Opus 5.6 | medium |
| 4 | Black Jack: extract pages and match bubbles | Opus 5.6 | high |
| 4 | Review `make_pairs.py`, leak check, dev split | Opus 5.6 | high |
| 4 | Read 50 pairs and hand-check matches | You | - |
| 5 | Review `train_lora.py`, loss mask, template comparison | Opus 5.6 | high |
| 5 | Work out why a score didn't move | Opus 5.6 | high |
| 6 | Merge, convert, quantize, score each size | Sonnet 5.6 | medium |
| 6 | Fill in the results table, draft the model card | Sonnet 5.6 | medium |
| 6 | Choose the model's licence | You | - |

- **Only want one model?** Opus 5.6 at medium, raised to high for the rows marked high.
- **Sonnet 5.6 (`claude-sonnet-5-6`)** costs half as much ($2 / $10) and suits work where mistakes are easy to spot. If it gets stuck twice on the same problem, switch to Opus.
- **Not needed by default:** Fable 5.2 ($8 / $40, twice the price of Opus 5.6). Try it only if Opus 5.6 at high effort can't solve a step 5 bug. Haiku 5.5 is very cheap, but there's too little simple bulk work here to make switching worth it.
- Prices are API rates as of 10 December 2026. The picks are a judgement, not tested on this project.
- **Don't use Claude as the teacher, or to write training pairs.** Anthropic's terms restrict using Claude's output to train other AI models, and you plan to publish this one. The plan assumes an open-weights teacher (step 3).

`teacher/make_pairs.py` and `train/train_lora.py` say "exercise first, ask for help when stuck". The plan keeps that: you write them, and Claude reviews them and gets you unstuck. Below, **You** marks work only you can do (phone, reading, licence calls) and **Claude** marks good work to hand over.

---

## 0. Set the pass mark (before any results)

OpenMantra is small (a few hundred pages), so chrF moves by about a point from noise alone. Set the bar with that in mind. Chosen on 25 December 2026, before any results. Leave them alone from here:

- chrF **within 2 points** of Hy-MT3, and a paired bootstrap that doesn't show a larger gap
- Phone speed **faster than Hy-MT3** on the same pages, any chapter, both timed in one sitting. 2x is the hope, not the pass mark
- Format failures **under 3 % of pages**, and no worse than Hy-MT3
- Skipped lines **under 1 %**, and no page skipped entirely (`scoring/skipped.py`). Added on 25 December 2026, after the baselines but before any training

Measure speed in seconds per page, not tokens/s: the two models have different tokenizers, so tokens/s doesn't compare them.

**Claude:** write `scoring/compare.py`. It reads two `results/*.json` files and prints the chrF gap with a paired bootstrap interval (sacrebleu has this built in).

## 1. Is it needed? (done)

- Hy-MT3 at 2 threads took 17 s and 31 s on the two test pages (pages 4 and 5 of the test chapter, 14 and 23 boxes). One run each, so treat small differences as noise.

**Gate A:** passed. Reading doesn't feel smooth yet, so go on.

## 2. Baselines (most of the risk is settled here)

1. `pip install -r requirements.txt`, clone OpenMantra into `data/open-mantra`.
2. `--limit 5` dry run against Hy-MT3, to check the pipeline end to end.
3. Full runs: Hy-MT3 Q4_K_M, untouched CAT 0.8B Q4_K_M.
4. Read 30 lines of each side by side, looking for wrong subject or object ("who did what") and lost honorifics. **Claude:** write `scoring/side_by_side.py` (fixed random seed, prints ja / reference / model A / model B).
5. **Do this early:** put untouched CAT 0.8B on the phone. Check that it loads, that the log doesn't say `unknown chat template`, and how many seconds per page it takes.

Expect untouched CAT to have many format failures with the app's numbered-line prompt. That's normal: teaching it the format is part of what training is for.

**Gate B. Choose one path:**
- CAT won't load on the phone: fix the C++ template handling (Claude, high effort) or pick another student **before** writing any training code.
- CAT isn't clearly faster on the phone: training won't fix that. Stop, or pick another student. Size suggests about 2x for the translation part (0.8B against 1.8B), but the tokenizer and architecture can eat into it, and finding and reading the text takes the same time as before.
- Untouched CAT already passes step 0: ship it (step 6), skip steps 3 to 5.
- Otherwise: go on.

## 3. Teacher

- **You:** pick the candidate (Hy-MT3 7B or other) and read its licence. Three questions: can its output train another model? Can that model be published? Are there region limits? This is your call; Claude can summarise a licence, but don't rely on that alone.
- Run `score.py` on it, and read it side by side too.

**Gate C:** the teacher's lead over Hy-MT3 1.8B must be clearly above zero on all 209 pages (paired bootstrap), with visibly better "who did what". If not, try another teacher or stop. This was "about 3 chrF or more", relaxed on 25 December 2026 after a 10-page try (35.5 against 33.3) but before the full run: the student only needs 30.8 to pass, so the old rule was stricter than it had to be.

## 4. Data

Sources, and what each is for:

| Source | Use | Watch out for |
|---|---|---|
| Manga109-s | Main training data: real Japanese manga text, English by the teacher | Access by request. Never share the data or our pairs. Name it in the model card. Carries the teacher's mistakes |
| Teacher-generated scenes | Later, for variety | Made-up dialogue can be stiff or repetitive |
| Say Hello to Black Jack | Later, as a second source | Check terms first. Medical drama: no fantasy or school-life speech |
| Business Scene Dialogue | Optional: following context | CC BY-NC-SA, non-commercial. Check before use |
| JESC (subtitles) | Optional: casual speech | Little context. Check the licence before use |
| OpenMantra | Testing only, never training | CC BY-NC 4.0 |
| ParallelFiction | Do not use | Web novels with fan translations |
| Pepper&Carrot | Do not use | The author prohibits AI derivation |

- **You:** request access to Manga109-s, and read and save the terms shown there. Any other source must follow the same rules (`data/README.md` rules: no scanlations, no official translations except Say Hello to Black Jack once its terms are checked, none of the five OpenMantra series). Check whether the source's licence lets you publish a model trained on it. Write the source of each batch in `data/README.md`.
- **You write** `teacher/make_pairs.py` (its docstring lists the steps). **Claude** reviews it. Two additions to its list:
  - drop any scene that shares a line with OpenMantra (leak check)
  - split dev by source or series, not by random page, so near-copies don't land in both train and dev. Hold back whole volumes, for Manga109-s and for Say Hello to Black Jack
- Say Hello to Black Jack (after the pilot), in this order, because a "no" on the terms makes the rest wasted work:
  1. **You:** read Shuho Sato's current terms, save a copy, and check they cover the English translation we use.
  2. Extract the JA and EN pages with our detector and OCR (English needs a different OCR), then match the bubbles.
  3. **You:** hand-check a sample of matched pairs. A wrong match teaches a wrong translation, and nothing crashes to warn you.
- Decide on non-commercial data before training, not after: it can't be taken out of a trained model, only trained again without it.
- Pilot: 500 Manga109-s pages (about 3 hours at the teacher's 22 s a page), from many volumes and genres and with plenty of very short lines, where untrained CAT does badly. **You** read 50 pairs by hand, watching for rudeness the Japanese doesn't have and invented names. If the teacher's mistakes show up in more than a few of them, fix the prompt or filter before scaling.

## 5. Train

- **You write** `train/train_lora.py`. **Claude** reviews it at high effort. Points to check:
  - prompt built only from `common/prompt.py` (CAT's short prompt, `number()`)
  - the tokenizer's chat template, rendered and **compared character for character** with the prompt llama.cpp builds for the same messages (llama-server's verbose prompt log)
  - loss masked to the reply only. Check it: print the tokens the loss is counted on for one example
- Overfit 100 pairs: the loss should go near zero and the model should repeat them back. If it can't, the bug is in the code, not the data.
- Train on 250 of the pilot pages, then on all 500, to see whether more data helps. For each: merge, convert and quantize (the step 6 recipe), and score **the GGUF**, not the PyTorch model.
- Compare with untouched CAT using `scoring/compare.py`.

**Gate D:** make more data only if the pilot beat untouched CAT by more than the noise, and 500 pages clearly beat 250. If 500 and 250 score about the same, improve the variety or quality instead. If neither beat untouched CAT, look at the data (step 4) before training longer.

## 6. Ship

- Follow `export/README.md`. A 0.8B model can lose more to 4-bit quantization than a bigger one, so score Q4_K_M, Q5_K_M and Q8_0. Keep the smallest one that passes step 0.
- **You:** time it on the phone, running Hy-MT3 and the new model on the same pages with the same settings.
- Fill in `results/results.md`: quality, size, PC speed, phone speed for every model tried.
- Model card (**Claude**, Sonnet is enough): base model and its MIT licence, the teacher and its licence, data sources (the terms require naming Manga109-s), test set, limits (OCR not tested, OpenMantra is five series, what the side-by-side reading found).
- **You:** if any non-commercial data was used in training, say so in the model card and decide the model's licence accordingly.

## Order of work at a glance

| Step | Who | Gate after it |
|---|---|---|
| 0 Pass mark | You, Claude: `compare.py` | - |
| 1 Time the app (done) | You | A: is it needed? Yes |
| 2 Baselines + CAT on phone | You, Claude: `side_by_side.py` | B: student viable? Already good enough? |
| 3 Teacher | You (licence), score run | C: teacher clearly better? |
| 4 Data pilot | You (terms, licences), you write, Claude reviews | Terms checked, 50 pairs read and sound |
| 5 Train pilot | You write, Claude reviews | D: did the score move? |
| 6 Ship | You (phone, model licence), Claude (card) | passes step 0 |
