# TikTok: does Video Jev's hook score predict views?

Run 2026-10-20.
Goal: test Video Jev's ad questions on real performance, a cleaner target than "the ad ran 60 days" (see `results/ads/README.md`).
The zero-shot sections below used nothing for training; the trained model is in its own section at the end.

## Data

- Retina's TikTok dataset (`~/agent-workspace/retina/main/tiktok-dataset`, README there): public posts, 7 to 60 days old when collected.
- Sample: 120 usable English creators with 25 or more video posts, 25 random posts each, 3,000 posts (seed 0, `sample.jsonl`).
- 2,881 scored; 119 videos failed to decode.
- Target: the post's views percentile within its own creator (0 to 1).
  It removes creator size: a post at 0.8 beat 80% of that creator's other posts.
- p-values: 1,000 shuffles of the target within each creator.

## Questions

The ad questions from `scripts/ads_jev.py`, with "What format is this video?" and no product question.
One pass per post at 2 fps, first 60 s, with audio.

## Results

Spearman between each answer and the views percentile, within each creator, averaged:

| Signal | rho | p |
|---|---|---|
| P(it is an ad) | -0.10 | 0.001 |
| Music | -0.08 | 0.001 |
| Speech | +0.07 | 0.01 |
| Hook strength | +0.04 | 0.03 |
| Face in first 3 s | +0.04 | 0.15 |
| P(AI-generated) | +0.02 | 0.24 |
| Duration | +0.02 | 0.28 |
| On-screen text | -0.03 | 0.22 |

- Hook strength: within each creator, the top quarter of posts by hook score sit at the 50.4th percentile of views, the bottom quarter at the 47.1th.
  Small but real (p 0.03), the same direction as the ads study (within-brand AUC 0.58).
- The strongest signal is "looks like an ad": posts Video Jev thinks are ads get fewer views than the same creator's other posts.
- Posts with speech do a little better; posts with music do a little worse.
- Format and hook type barely move views, except rare cinematic and animation posts (mean 35th and 33rd percentile, n 52 and 9).
- Hook strength by niche ranges from rho 0.23 (food, n 146) to -0.06 (tech, n 173); single niches are too small to trust.
- No face in the first 3 s, the one ad signal that held within brand, shows nothing here (49.8 against 49.9).

## Cost

1.19 s per post on an H200, about 7,000 tokens per post, about $4.50 for the run.

## Files

- `scripts/tiktok_jev.py`: sample, copy videos R2 to the Modal volume, score (`jev.jsonl`, smoke test `jev_smoke100.jsonl`).
- `scripts/tiktok_analyse.py`: the tables above (`summary.json`).

## Trained: tt-joint (2026-10-21)

**Question:** does training on views beat the untrained hook score, on creators the model never saw?

**Setup:** `tt-joint`, started from `g4-joint`, trained on TikTok views plus a slice of every G4 task so the old tasks keep working.
- Data: `vjev/tiktok.py`, split by creator: train 11,085 posts (325 creators), val 1,018 (30), test 3,169 (60).
- Test creators are 60 of the 120 creators of the zero-shot run above, picked by hash, so both compare on the same people.
- Question: "Compared with the same creator's other recent posts, how many views will it get?", 10 levels (deciles of the within-creator percentile).
- Input: the post's caption and duration, plus up to 60 s at 2 fps with audio.
- 2,023 steps, 7.7 h on one H200. Checkpoint: best mean val over all tasks (step 1,800).
- Test scored once (`predict` on the deployed app), 3,013 posts from 59 creators (the rest failed to decode).

**Results** (within-creator Spearman between the model's expected decile and the views percentile, p from 1,000 within-creator shuffles)

| Signal | Posts | rho | p | Top vs bottom quarter (mean percentile) |
|---|---|---|---|---|
| tt-joint, all test posts | 3,013 | **0.11** | 0.001 | 53.9 vs 45.2 |
| tt-joint, posts both models scored | 1,431 | **0.13** | 0.001 | 54.6 vs 45.5 |
| Untrained hook strength, same posts | 1,431 | 0.08 | 0.003 | 51.6 vs 45.3 |

- Trained minus untrained on the same posts: +0.046, 95% interval -0.03 to +0.12 (2,000 bootstraps over creators). It is better 88% of the time: likely, not proven.
- Val Spearman peaked at 0.22 (step 1,200) on 200 posts; test is lower, so val was optimistic.
- The probabilities are almost flat (each decile 0.09 to 0.11). The model ranks a creator's posts a little, but it is not confident about any one post.
- On these 60 creators the untrained hook score does better (0.08) than on all 119 (0.04).
- Old tasks on val (200 clips each) look like G4: visual quality 0.82, real or AI AUC 0.97, FunQA HIT@1 0.79. Not re-scored on test.

**Post age explains as much as the model.**
- Within creator, post age at snapshot alone gives rho 0.13 on all 20,737 posts, and 0.15 on the test posts: older posts have had longer to collect views.
- The model never sees post age, and its signal is separate from it: rho with age is -0.06, and against an age-adjusted target it still gets 0.13.
- So a large part of the target is noise to a video-only model.
  The data size was not tested.

**Takeaway:** views are hard to predict from the video alone, even within a creator. Training helps a little and shows the head can learn the target, but a 0.13 rank correlation is a weak signal for one post.

Not tried (stopped here on cost): post age in the input, a half-data run to test data size, a pairwise "which post got more views" target.

Files: `scripts/tiktok_trained.py` (`trained_summary.json`). Predictions: `/data/preds/tt-joint-tt-test.jsonl` on the volume.
