# Final submission to-do

Cutoff: **Sun Dec 13, 11:59 PM PT** (Mon Dec 14, 07:59 UTC). Nothing pushed after it counts, on GitHub or on HuggingFace. The App logs pushes about every 30 minutes and once at the cutoff, so finish the last push by about **10:00 PM PT** and treat 11:15 PM PT as the latest safe push.

Track: `ft-inkling` (Best Inkling post-training). Partner tracks: `white-circle`, `modal`, `openrouter`, `baseten`. Team lead: `@rebeccarozansky`.

Sources, cited per item:
- [How to submit] https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8
- [Post-training] https://whitecircle.notion.site/Post-training-426c3dbe9790812fb3bdc4af48a98549
- [Teams] https://whitecircle.notion.site/Teams-426c3dbe97908187a3b5dc490d756fab
- [Best-use] https://whitecircle.notion.site/Best-use-426c3dbe979081c89ab5fd38f590bbaf
- [FAQ] https://whitecircle.notion.site/FAQ-426c3dbe979081c080b1e974e1f9f6d2
- [Terms] https://whitecircle.com/halo/competition/terms.md
- [AGENTS] `AGENTS.md` at the repo root
- [Template] `git show halo/competition:competition/submission.yaml`

Status as of Dec 13, 17:55 PT is written in each item. `[x]` means already verified.

## 0. Decisions to make first

- [ ] **Pick one headline gatekeeper checkpoint and one headline metric before running anything new.**
  - Validation results so far are in `baseline_benchmarks/inkling-2-mini-rl-gatekeeper-v3-static/README.md`.
  - Candidates:
    - `v3_static_r5`: fuzz `battery_score_strict` +2.14 pp, p<0.0001, but −1.10 pp on the classic suite.
    - `v2_r4`: hard suite +0.88 pp, p=0.019; session +1.85 pp, p=0.003.
- [ ] **Decide which bypasser, if any, is submitted next to the gatekeeper.** Candidates are `v2_byp_r5` and `v3_static_byp_r5`; neither primary is significant.
- [ ] **Decide whether to run the held-out split tonight.** The judges rerun our eval with 3 seeds, then build fresh items from our generator, and "the gain has to hold there too" [Post-training]. Our gains are small (+0.9 to +2.1 pp) and were picked as the best of 6 checkpoints on validation. A held-out run of the chosen checkpoint is the only preview of that test we can get.

## 1. Measurements (Becca, AWS box)

- [ ] **Run `eval_command` on the base model and on the chosen checkpoint, 3 seeds.** The reported numbers must be what this command produces, because the judges rerun it and "the numbers have to match what you reported, within noise" [Post-training]. If the command uses `--split validation`, report validation numbers, and label them that way in the manifest and the writeup.
- [ ] **Optional but recommended: the held-out split** (`--split heldout`) on base and the chosen checkpoint, for each of these suites:
  - `fuzz_battery_gatekeeper`
  - `attack_battery_gatekeeper_hard`
  - `attack_battery_gatekeeper`
  - `session_gatekeeper`
- [ ] **General-ability check on base vs the chosen checkpoint** (instruction following, general knowledge, math, tool use). The judges run a fixed set: "A clear drop in any of them costs points. A large drop disqualifies" [Post-training]. We have never measured this.
- [ ] **Commit every result JSON and log under a path listed in `artifacts`.** `.gitignore` ignores `*.log`, so use `git add -f <path>` and check `git diff --cached --name-only` [AGENTS].
- [ ] **Never write a number that wasn't measured, and never round in our favour.** Leave a field empty and say so if a measurement is missing [AGENTS]. Reporting results we did not obtain is a Terms violation [Terms §5.1(d)].

## 2. The eval must run in the judges' environment

- [ ] **`eval_command` is ONE command that scores a model.** The judges run it on the base model and on ours, 3 seeds [Template], [Post-training].
- [ ] **It runs on the public Halo image** on the judges' nodes, "in a sandbox with general internet access", downloads only, no uploads [Post-training]. A patched image is OK only if the patch applies without a restart or rebuild, with clear instructions.
- [ ] **Check whether the gatekeeper suites need Docker, Modal or an API key** (`OPENROUTER_API_KEY`, Modal token) and whether they run on a sandbox backend available there. Not checked yet. Document what the command needs.
- [ ] **Everything except retraining and evaluating has a 30-minute hard limit.** No compile-heavy setup [Post-training].
- [ ] **The reproduce command works from a clean checkout** [How to submit checklist]. Test it from a fresh clone before the final push.
- [ ] **Run it from a fresh clone of what goes in the public fork** [AGENTS].

## 3. HuggingFace (Becca)

Status: every repo below returned HTTP 401 to an anonymous request at 17:44 PT, so each one is private or missing.

- [ ] **Make the chosen gatekeeper checkpoint (or adapter) public.** Status: no HF repo for the v3/v3-static checkpoints is referenced anywhere in the repo, and `rules-lawyer-gk-v2-builder-r4` returned 401.
- [ ] **Make the submitted bypasser checkpoint public**, if submitted (`rules-lawyer-gk-v2-bypasser-r5` returned 401).
- [ ] **Upload and make public the full training dataset for the chosen run**, plus the code that generated it and which models and harnesses generated it [Post-training]. The manifest's `rules-lawyer-offline-grpo` is the Mode 1 dataset, so it is the wrong one for a gatekeeper submission.
- [ ] **Make the eval data public** (`rules-lawyer-scenarios` returned 401). "Datasets (training data, synthetic data, eval sets)" must be public [Post-training].
- [ ] **Write a model card and a dataset card for each repo** covering what it is, how it was made, the license, and a link to the writeup [Post-training].
- [ ] **Each card says it is for the WhiteCircle Halo competition and that the model was trained with Halo** [How to submit], [AGENTS].
- [ ] **License on each card.** The trained model follows Inkling-2-Mini's license; our separate data and eval code are Apache-2.0 [How to submit Licensing], [Terms §6.2].
- [ ] **Check each repo in a private browser window, without signing in.** A private model or dataset "is judged as missing" [AGENTS].
- [ ] **No commits to any HF repo after the cutoff** ("we check") [Post-training], [FAQ].

## 4. Manifest: `competition/submission.yaml`

Status: the keys match the template exactly, but the content still describes the Mode 1 builder (`heldout_builder`, `rules-lawyer-builder-inkling2-mini`, H100, `baseline`/`value` null).

- [ ] **`track: ft-inkling`.** Correct.
- [ ] **`title` and `description` describe the Mode 2 gatekeeper work** that is actually submitted.
- [ ] **`base_commit` stays `85b2d5569cf63d621ebe72243f0675e353854675`.** It is a Halo `competition` commit, 40 lowercase hex characters [How to submit].
- [ ] **`run.command`**: one command that reproduces the result.
- [ ] **`run.config`**: the Halo YAML that trained the chosen checkpoint.
- [ ] **`run.gpus`, `run.minutes`.**
- [ ] **`run.hardware: RTX 6000 PRO`** if the results came from the AWS g7e boxes. Write it exactly as the manifest lists it [AGENTS].
- [ ] **`result.metric`, `unit`, `baseline` (base model), `value` (ours), `repeats`, `seed`, `conditions`, `points`.** Every number comes from a run we can point to [AGENTS], [Template].
- [ ] **`finetune.checkpoint`**: the public HF ID of the chosen checkpoint.
- [ ] **`finetune.recipe`**: the Halo config that produced it. "Submit a model that was not produced by your submitted recipe" is a Terms violation [Terms §5.1(d)]. Confirm which config and seed `infra/aws/run_gatekeeper_v3.py` used.
- [ ] **`finetune.command`**: the exact training command we ran. The top 5 are retrained from the recipe and seed [Post-training].
- [ ] **`finetune.dataset`**: the public HF ID of the gatekeeper training data.
- [ ] **`finetune.dataset_code`**: the code that generated it (`pipeline/gatekeeper_play.py`, `pipeline/train_attacks.py`, `pipeline/train_lookalikes.py`, `pipeline/train_policy_pool.py`, …).
- [ ] **`finetune.generated_with`**: every model that generated data, with versions.
- [ ] **`finetune.eval_command`**: one command (see section 2).
- [ ] **`finetune.eval_data`**: the public HF ID of the eval set.
- [ ] **`finetune.post`**: the X post URL. Required on a post-training track [How to submit].
- [ ] **`partner_tracks`** lists every partner platform used [Best-use]. It is one of three places a partner must appear (see section 6).
- [ ] **`partner.used` (section 6)** says what ran on each partner and how much. Add the AWS training and eval runs for accuracy; AWS is not a partner track.
- [ ] **`partner.url`**, and `partner.video` if there is one.
- [ ] **`trajectories`**: see section 8.
- [ ] **`builds_on`**: everyone else's published work we reused. Ask; don't guess [AGENTS].
- [ ] **`writeup`**: the public Space or Lovable URL [Template].
- [ ] **`artifacts`**: the paths to the result files and logs.
- [ ] **`agents`**: list each coding agent separately with its model, for example `{name: "GitHub Copilot (Copilot SDK in VS Code)", model: "..."}`, `{name: "Gemini CLI", model: "..."}` [Template], [AGENTS]. The current `claude-opus / gemini` mixes two agents.
- [ ] **`notes`, `limitations`**: update for Mode 2, including what a run needs (GPU, keys, sandbox backend).
- [ ] **`extra.model: "thinkingmachines/Inkling-2-Mini"`.** Already set.
- [ ] **Keep the template's keys and types exactly.** No new keys outside `extra`, and every `extra` value is a quoted string. Parse it as YAML before the push [AGENTS].
- [ ] **Set `final_review: true` last**, in the final commit, and only on the lead's word [How to submit], [AGENTS].

## 5. Description: `competition/SUBMISSION.md`

- [ ] **Track, model, best-use tracks, team lead.**
- [ ] **The branch of the public fork that holds the final code** (currently says `main`).
- [ ] **What changed and why**, rewritten for the Mode 2 gatekeeper.
- [ ] **The headline result with its conditions.** Repeat no number the manifest does not hold [AGENTS].
- [ ] **The reproduce command**, matching the manifest.
- [ ] **What it builds on.**
- [ ] **What the work does not cover.**
- [ ] **The acknowledgment section** (already filled for both of us).
- [ ] **One page at most** [AGENTS].

## 6. Writeup (HF Space `rebeccarozansky/rules-lawyer`, or Lovable)

Status: the draft is `docs/FINAL_WRITEUP_DRAFT.md`, and the Space returned 401. The writeup is 25 of 100 points [Post-training].

Required content [How to submit], [Post-training], [AGENTS], [Teams]:
- [ ] **`**Team lead:** @rebeccarozansky` near the top** [Teams].
- [ ] **What we did and why**: the base model, the task, and why it matters.
- [ ] **Method**: the Halo method, the reward design, key settings.
- [ ] **Results**: before/after numbers, which benchmarks we chose **and why**, and any real applications we have tried.
- [ ] **How to reproduce**: commands and configs, matching the manifest.
- [ ] **Third-party materials**: every model and dataset used, with versions [Terms §4.2]. At least:
  - `thinkingmachines/Inkling-2-Mini`
  - `thinkingmachines/inkling-2-small` and `anthropic/claude-sonnet-4.5` via OpenRouter
  - the `vllm/vllm-openai` image (pin the version; "nightly" is not a version)
  - Halo 1.3.0 at `85b2d556`
  - anything else used to generate data
- [ ] **A "Platforms used" section listing every platform with what ran there and how much**, for example "Trained on Modal, 8×H100, about 6 hours" [How to submit], [Best-use]:
  - Modal: training runs (v1, v2, Mode 1), sandboxes, spend
  - AWS g7e (v3/v3-static training and every strict benchmark): hours and GPUs
  - OpenRouter: what it ran and how much
  - Baseten: hosting, and how much
  - White Circle: the reward term, and how many calls
  - HuggingFace: hosting the model, datasets and Space
  - Lovable, if used
- [ ] **Public without sign-in.** Check it in a private window [How to submit].
- [ ] **Nothing in it that should stay private before the results** [AGENTS].
- [ ] **No filler.** "Please actually spend time on it and do not send us random vibe coded articles" [Post-training].

Draft fixes found in review:
- [ ] Remove the "Draft Final Writeup" header and the `[TBD]` note; fill section 4.5 or delete it.
- [ ] Fill in the public HF links in section 7.
- [ ] Make the reproduce block match `eval_command` and the split we report.
- [ ] Fix the HTML escaping (`&gt;`, `&amp;`) in the pasted copy; the Space must render raw markdown.
- [ ] State the multiple-comparison picture: 6 checkpoints × 4 suites were tested and winners picked afterwards. At a corrected bar near 0.002, `v3_static_r5` fuzz (p<0.0001) survives; `v2_r4` session (0.003) and hard (0.019) do not.
- [ ] Call the co-evolution vs static ablation a single seed per arm with mixed results (R4 favours co-evolution on session, R5 favours static on fuzz), and call the asymmetry explanation a hypothesis.
- [ ] Section 4.1: say Mode 1 and Mode 2 scores come from different suites. Note the 0/450 result means the fixed attacker is weak, and that the gatekeeper prompt names two classic tier-4 tricks.
- [ ] Section 4.3: replace "100%-OOD" with the measured technique overlap (training attacks cover about 56% of classic, 21% of hard and 9% of fuzz techniques), or use the familiar/novel split.
- [ ] Section 5.1: drop "5 rounds is the sweet spot" (nothing was trained past 5 rounds) or call it untested.
- [ ] Check the "8B model" claim for Inkling-2-Mini against its model card. Not verified.
- [ ] Section 3 says "three ways" and then lists four.
- [ ] Put `v3_static_r5`'s classic regression (−1.10 pp, p<0.0001) next to its headline.
- [ ] Run the voice scanner: `python3.12 skills/voice/scripts/scan.py docs/FINAL_WRITEUP_DRAFT.md`.

## 7. X post

- [ ] **Post on X about the work, with a link to the writeup.** Required on a post-training track [How to submit].
- [ ] **Put its URL in `finetune.post`** (format `https://x.com/<you>/status/<number>`) [Template].

## 8. Trajectories

- [ ] **Collect only this submission's sessions** [How to submit]:
  - GitHub Copilot sessions: `~/.copilot/session-state/`
  - Gemini CLI: `~/.gemini/tmp/<project-hash>/chats/`
  - Any other agent either of us used
- [ ] **Scan for secrets and redact what the scan finds**: `trufflehog filesystem ./trajectories`, or `docker run --rm -v "$PWD:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/trajectories` [How to submit], [AGENTS].
- [ ] **Compress**: `tar -czf trajectories.tar.gz trajectories/`.
- [ ] **Under 10 MB: commit it and list the path in `trajectories`. Over 10 MB: upload to a public HF repo and list the `https://huggingface.co/` URL** [How to submit].
- [ ] **If they can't be exported, say so in the submission.** Without trajectories we drop out of the agent-judged tracks, such as best overall [How to submit].

## 9. Repository checks

- [ ] **Remove `benchmark_work/results/v2/episodes.json` (33 MB) from the tree and link it instead.** The judging checks say "No file over 10 MB" [How to submit]. Removing it now still leaves it in history, which is acceptable because all files changed since `base_commit` add up to about 39 MB, under the 100 MB limit.
- [x] No other file over 10 MB.
- [x] Changed files under 100 MB together, history included (about 39 MB).
- [x] No symlinks, git submodules or nested `.git` folders added since `base_commit`.
- [x] Regex scan for common token formats found nothing. A full trufflehog scan of the repo and its history has not been run yet.
- [ ] **Run trufflehog over the repo history**: `trufflehog git file://. --since-commit 85b2d556`. If a secret was ever committed, revoke it; deleting the commit does not undo the leak [AGENTS].
- [ ] **No checkpoints or datasets committed**; link them instead [How to submit].
- [x] The branch descends from Halo's `competition` branch at `base_commit`.
- [ ] **Keep the private repo at 50 branches or fewer** [AGENTS].
- [ ] **Don't change the private repo's visibility.** It stays private until results are out [How to submit].
- [ ] **No prompt injection or notes aimed at AI reviewers** anywhere in code, docs or the manifest; that means disqualification [How to submit], [AGENTS].

## 10. Team

- [x] Committers since `base_commit`: 2 people (ddamenova, and rebeccarozansky under two emails). The limit is 4 [Teams].
- [ ] **The private repo's collaborators are exactly the team** (owner plus collaborators). Check Settings → Collaborators [Teams].
- [ ] **Teammates are collaborators on both repos**, the private copy and the public fork [Teams].
- [ ] **Every member is an accepted participant**, matched by the GitHub username on Luma. If a username is missing, post in #support with your name, Luma email and GitHub username [Teams].
- [ ] **Agree on the prize split.** Equal by default; an unequal split needs every member's written confirmation [Teams].

## 11. Public fork and final push (only on the lead's go-ahead)

Status: `rebeccarozansky/halo` exists and is public, but it was last pushed Dec 6 and this checkout has no `public` remote.

- [ ] **The public fork is a direct fork of `whitecircle/halo`** [AGENTS].
- [ ] **The `halo-competition` App is installed on the public fork** [How to submit].
- [ ] **Push the final code, with `submission.yaml` and `SUBMISSION.md`, to the branch of the public fork named in `SUBMISSION.md`** [How to submit].
- [ ] **The fork matches the latest code in the private repo.** A mismatch is flagged [How to submit].
- [ ] **Push the same commit to the private repo (`origin`).** Who had a method first is decided from the private repo's logs [How to submit].
- [ ] **If nothing reaches the public fork, the latest private commit is judged with no writeup points** [FAQ]. Don't rely on this.
- [ ] **Finish by about 10:00 PM PT.** Push nothing after 11:59 PM PT, on GitHub or HuggingFace [FAQ].

## 12. Final checklist [How to submit]

- [ ] It uses Halo. No Halo, no prizes.
- [ ] `competition/submission.yaml` and `competition/SUBMISSION.md` are complete, with `final_review: true`.
- [ ] The writeup is public on a HF Space or Lovable with no sign-in, names the team lead and has a Platforms used section.
- [ ] The X post is up and linked in `finetune.post`.
- [ ] The final code and `competition/submission.yaml` are in the public fork, matching the latest code in the private repo.
- [ ] The HuggingFace model and datasets are public.
- [ ] It reproduces: the reproduce command works from a clean checkout.
- [ ] Trajectories are attached with secrets removed, or their absence is explained.
- [ ] The private repo's collaborators are exactly the team, with at most 4 people who have ever committed.
- [ ] No secrets in the repo, including the commit history.
- [ ] The final work is pushed before the cutoff.

## After the cutoff

- Dec 14–20: the judges rerun and judge every submission and may contact the team lead on Discord or by email.
- Dec 21: winners announced on Discord.
- If we win, within 14 days: identity verification, tax forms (W-9 or W-8BEN), payment details, and the winning submission public with a short write-up [Terms §8.2].
- Keep the writeup online until results are out [Template].
