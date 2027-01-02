# Party recap video: the 30-minute run

Everything runs from the release checkout. Python for stats: the repo venv; Python for video: a venv with
`manim` and `edge-tts` (`python -m venv manim-venv && manim-venv/Scripts/pip install manim edge-tts`).
Node deps: `cd scripts/party_video && npm install`. Needs ffmpeg, Chrome, and LaTeX (optional) on PATH.

| Time | Step | Command / who |
|---|---|---|
| T-30 | Pull, stage primaries, check, start server :8790 | `python scripts/party_sync.py --list party.txt` |
| T-28 | Round-robin stats + clip replays (~1 min per pair on 12 workers) | `python scripts/party_recap.py --list party.txt --rounds 40` |
| T-25 | **In parallel, one subagent per person:** read `entries/<name>/<bot>/` and `stats.json`, write `replays/recap/<date>/explainers/<bot slug>.py` (brief below) | Claude |
| T-25 | Roasts + approach lines → `roasts.json` (brutal; people too) | Claude, from stats.json + code |
| T-20 | Award art (Gemini / agy image-generator) → `art/award_<k>.png` | `agy -p ...`; images land in `~/.gemini/antigravity-cli/brain/<id>/`, copy them over |
| T-18 | Deck | `python scripts/party_recap_deck.py replays/recap/<date>` |
| T-17 | Video (narration, stills, 1.5x clips, b-roll, explainers, concat) | `manim-venv/Scripts/python scripts/party_video/compose.py replays/recap/<date> --jobs 3` |
| T-5 | Gemini watches `video/recap.mp4` and lists problems (cut-off text, sync, dead air); fix + re-run (cached) | `agy -p "watch ... list issues with timestamps"` |
| T-0 | Play `video/recap.mp4` fullscreen over Parsec | |

Re-runs are cached: editing `video_script.json`, `roasts.json` or one explainer redoes only what changed.

## Subagent brief (one per person)

> Write a Manim explainer of <owner>'s bot <bot name> for the party recap video. Read its code in
> `entries/<owner>/<bot>/` and its numbers in `replays/recap/<date>/stats.json` (params, LOC, obs version,
> win rate, kill causes). Save `replays/recap/<date>/explainers/<bot slug>.py` with `from kit import *` and
> `class Explainer(BeatScene)` (see `scripts/party_video/explainers/kit.py` and the two examples there).
> Rules:
> - 3 to 5 `BEATS`, plain spoken sentences, **under 30 s of narration total** (render refuses longer; ~14 chars/s).
> - Explain what is actually special about *this* bot's architecture, concretely (layer sizes, the rule
>   order, the features it computes, the search it runs). One dry joke at most; the roasts are elsewhere.
> - Layout: `title_card()` first; every composition goes through `place()`; nothing may leave the frame;
>   prefer kit blocks (obs_vector, mlp, pulse, conv_stack, heads, decision_stack, arena, entity, param_counter).
> - Set `BROLL = True` for roughly every other person (transparent render over their blurred gameplay).
> - Test with `manim-venv/Scripts/python scripts/party_video/render_explainer.py <file> <tmp dir>`, then look
>   at frames (`ffmpeg -ss <t> -i <tmp>/explainer_silent.* -frames:v 1 f.png`) for cut-off or off-centre items.

## Voice
Microsoft neural TTS (edge-tts), `TTS_VOICE=en-US-AvaNeural` (default). Gemini TTS: `TTS_ENGINE=gemini`
(voice Kore) needs a billed key; the free tier allows only a few requests a day.

## Callbacks to past tournaments
Past bots and results are in `docs/tournaments/<date>/`. Roasts and explainers tell how everyone's bots work, so they
stay in that folder on the branch of the event (December 20: `party/event-tools`), not on `main`. Before writing roasts.json, read the
latest one and work callbacks into the narration: rank changes ("last time, dead last"), running jokes, and
whether last year's roasts got fixed. Reuse explainer scenes for returning architectures.
