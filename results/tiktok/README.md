# TikTok: does Video Jev's hook score predict views?

Run 2026-10-20.
Goal: test Video Jev's ad questions on real performance, a cleaner target than "the ad ran 60 days" (see `results/ads/README.md`).
Evaluation only: nothing here was used to train.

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
