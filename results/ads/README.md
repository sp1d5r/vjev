# Competitor ads: what Video Jev can tell from the video itself

Started 2026-10-19.
Goal: repeat the "Jev read 4,367 Meta ads" posts on X, but from the video and sound, not from the ad copy.
Status: first pass done.
None of these questions were trained, so every answer here is zero-shot.

## Data

- Source: the Meta Ad Library, scraped with Apify (`apify/facebook-ads-scraper`), video ads only.
- 22 AI brands (ChatGPT, Claude, Cursor, ElevenLabs, Runway, Suno, Grammarly, CapCut and others; see `scripts/ads_scrape.py`).
- 1,341 ads scraped, then deduplicated by Meta's video asset id: 777 unique video ads.
- Every ad started on or before 2026-08-19, so every ad had 60 days to run before the scrape on 2026-10-18.
- Label: "survived" means the ad ran 60 days or more. 124 of 777 survived (16%).
- Negatives for "is this an ad?": 300 FunQA test clips (funny, creative and magic clips, not ads).
- Cost: about $7.50 of Apify credit.

## Questions

One Video Jev pass per ad at 2 fps, first 60 s, with audio, plus the trained AI-generated question.

| Name | Type | Question |
|---|---|---|
| is_ad | noul | Is this video an advertisement? |
| format | choice | What format is this ad? (UGC, demo, testimonial, text, animation, cinematic, skit) |
| hook | choice | What grabs attention in the first three seconds? (question, claim, problem, result first, visual, talking, logo) |
| hook_strength | score 1-5 | How likely are the first three seconds to stop someone scrolling? |
| face_open | noul | Is a person's face on screen in the first three seconds? |
| speech, music, on_screen_text | noul | Speech? Music? Text on screen? |
| product_moment | moment | When is the product first shown on screen? |
| ai_generated | noul | The trained real-or-AI question. |

## How far to trust the answers

**Ad or not.**
AUC 0.983 for ads against FunQA clips.
Mean P(ad) is 0.82 on ads and 0.12 on FunQA clips.

**Agreement with Gemini 2.5 Flash** (199 random ads).
Gemini watched the same mp4 and answered the same questions.
It is a second model, not a human, so this measures agreement, not truth.

| Question | Agreement | Gemini's most common answer alone |
|---|---|---|
| face in first 3 s | 0.92 | 0.67 |
| music | 0.87 | 0.74 |
| speech | 0.83 | 0.64 |
| format | 0.74 | 0.38 |
| hook type | 0.45 | 0.25 |
| on-screen text | 0.99 | 0.99 (nearly every ad has text, so this question tells nothing) |

- AI-generated: AUC 0.86 against Gemini's yes/no.
- Hook strength: Spearman 0.28 with Gemini's 1 to 5 score. Weak.
- Product first shown: within 2 s of Gemini on 49% of ads, Spearman 0.30. Weak.
- The most common format mix-up is Jev "demo" where Gemini says "UGC" (13 of 199).

**By eye** (6 random ads, frame strips only): format right on 5 of 6 (a Grammarly talking head was called "demo"), face right on 5 of 6.
A Luma ad made of AI images got P(AI) = 0.98, which is right.
But Video Jev also calls motion-graphics ads "AI-generated" (Hedra and another Luma ad at P = 0.95).
The trained question learned "not filmed by a camera", so read P(AI) on ads as "synthetic or motion graphics".

**Use with confidence:** is it an ad, face, speech, music, format.
**Use with care:** hook type, AI-generated.
**Not yet useful:** hook strength, product timing, on-screen text.
These last ones need training data.

## Survival results

Brand matters most.
11 of 22 brands kept no ad for 60 days, including Claude, ChatGPT and Cursor (Suno ran 70 ads in August, each for about 5 days).
Zapier kept 81%, Runway 56%.
So raw "format X survives longer" tables mostly show which brands use format X.

Raw rates (all 777 ads, Wilson 95% CI):

| Format | Share | Survived 60 days |
|---|---|---|
| demo | 37% | 18.7% (14.6-23.6) |
| UGC | 36% | 11.3% (8.2-15.6) |
| animation | 11% | 27.7% (19.2-38.2) |
| cinematic | 9% | 15.5% (8.9-25.7) |
| skit | 4% | 2.9% (0.5-14.9) |

Within brand (each ad compared with its own brand's rate; p from 500 within-brand label shuffles):

| Signal | Effect | p |
|---|---|---|
| No face in the first 3 s | +3.3 points | 0.01 |
| Jev hook strength | AUC 0.58 | 0.05 |
| Jev P(AI or synthetic) | AUC 0.58 | 0.04 |
| Demo minus UGC | +2.5 points | 0.26 (not significant) |
| "Result first" hook | +1.6 points | 0.31 (not significant) |

What we can say:
- Raw tables like the X posts show big format gaps (UGC 11% against animation 28%). Most of that gap is the brand.
- Within a brand, openings without a face, and synthetic or motion-graphic footage, run a little longer.
- Video Jev's hook strength score has a small but real link to survival, even though it agrees only weakly with Gemini.

## Speed and cost

- Video Jev: 1.0 s per ad on one H200 for both passes (median 0.86 s), about 6,700 input tokens per ad.
- At about $4.50 per H200 hour that is about $0.0013 per ad: about $1 for all 777 ads, plus 1.5 minutes to load the model.
- Gemini 2.5 Flash on the same videos: about 10,700 input and 480 output tokens per ad, about $0.004 per ad.
- Text Jev in the X posts: about $0.00006 per ad (onjas_6: $0.27 for 4,367 ads), but it reads about 50 tokens of ad copy, not the video.

## Files

- `scripts/ads_scrape.py`: scrape and index (`ads.jsonl`). The raw dump `raw/` is not committed, because it holds signed video URLs.
- `scripts/ads_jev.py`: download to the Modal volume (`/data/ads/videos`) and score (`jev.jsonl`, `jev_negatives.jsonl`).
- `scripts/ads_gemini.py`: Gemini reference labels (`gemini.jsonl`).
- `scripts/ads_analyse.py`: all tables above (`summary.json`).

## Next

- Hand-label about 200 ads for hook type, hook strength and product timing, and train those questions.
- Take ads from more brands and from outside AI, and more ads per brand, so within-brand tests have more power.
- Virlo (`VIRLO_API_KEY`) does not analyse a given mp4. Its agents return organic TikTok, Reels and Shorts videos with 79 AI-made fields (hook type, visual hook, format). That could be a cheap source of training labels for the hook questions.
