# Reels bot

Makes 1080×1920 reels and posts them to Instagram through the official API. Two kinds:

- **Talking photos:** a picture from your gallery speaks your words, with matching lips, blinking and head movement.
- **Quote reels:** AI scenes with quote text on top.

## Talking photos

### From your phone
**To try it:** open **[Make a talking photo](../../actions/workflows/talking-photo.yml)** in your phone's browser,
signed in to GitHub. Tap **Run workflow**, then the green **Run workflow** button. The form is already filled in with
an example. When the run is done, its page shows a link to the video.

**With your own picture:**
1. Upload it to the [photos folder](../../upload/main/photos). In a public repository everyone can see it, so first
   read [Public or private](#public-or-private).
2. Open the same form, and change the photo name, who is in it, and the words.
3. **quality: free** makes the real thing at no cost, but slowly. **preview** takes a few minutes and shows the
   framing, voice and captions, without mouth movement. **budget** and **best** are quick and look better, and cost
   money.

### From a computer
```bash
pip install -r requirements.txt        # also needs ffmpeg
python reelbot.py check photos/me.jpg  # is this photo good for talking?
python reelbot.py talk --photo photos/me.jpg --photo-of me --dry-run \
    --script "Discipline is choosing what you want most, | over what you want now."
```
`|` or a new line makes a short pause. Remove `--dry-run` to make the real one, add `--engine best` for a paid
engine, and add `--post` to publish it.

### Quality and price
| Quality | Engine | Price on fal.ai | 15-second reel |
|---|---|---|---|
| `free` (normal) | Ditto, on GitHub's computer or yours | free | 30–60 minutes of waiting |
| `budget` | HeyGen Avatar 6 Turbo | $0.05 per second | about $0.75 |
| `best` | HeyGen Avatar 6 | $0.10 per second | about $1.50 |
| `omnihuman` | OmniHuman 2 | $0.105 per second | about $1.60 |
| `preview` (`--dry-run`) | none | free | a minute or two |

- **`free`** needs a clear human face. It moves the head, face and shoulders, not the hands. It downloads 3.4 GB of
  models the first time. On GitHub, expect about 2 minutes of waiting per second of speech in a public repository,
  and 4 in a private one. These are estimates from an imitation of GitHub's computers.
- **Paid engines** need a `FAL_KEY`. They also move the upper body and hands. If the photo has no human face they can
  use, it goes to Kling AI Avatar 2 ($0.056 per second), which also handles pets, cartoons and statues.
- The price is shown before each video is made. Speech longer than 30 seconds is refused unless you raise
  `talk.max_seconds` in `config.json`. A retry reuses a video you already paid or waited for.

### Which photos work
Any phone format works (HEIC, JPG, PNG, WebP), and so do sideways photos, landscape shots and group photos.
For a group, choose who speaks with `--face left`, `right`, or a number counted from the left.

The most real-looking results come from a sharp photo, facing the camera, with even light and nothing covering the
face. `check` warns you about blurry, dark, tiny and side-on faces. These can still work: in tests of the free engine
on people who do not exist, a big smile, glasses, a dark night selfie, a side view and a face far away all spoke
naturally. A face that is small in the photo stays a little soft.

### The voice
- **Your own voice is the most convincing.** Record a voice note, put it in `voices/`, and use
  `--audio voices/note.m4a`. Noise and dead air are removed. Add the same words as `--script` to get captions.
- **Free voices:** `deep`, `warm`, `energetic`, `british`, `woman` and `british-woman`. They were designed from written
  descriptions, so they are nobody's real voice. English only. You can write `[sigh]`, `[chuckle]` or `[laugh]` in the
  script.
- **Other languages:** use one of the simpler Kokoro voices, for example `"voice": "kokoro:hf_alpha"` for Hindi or
  `"kokoro:em_alex"` for Spanish.
- **ElevenLabs** (paid, about 2 cents a reel): `"voice": "eleven:Brian"`. Needs a `FAL_KEY`.

### In the daily queue
Add this to `queue.json`:
```json
{
  "id": "15-discipline",
  "status": "pending",
  "type": "talk",
  "photo": "photos/me.jpg",
  "photo_of": "me",
  "script": ["Discipline is choosing what you want most,", "over what you want now."],
  "voice": "deep",
  "grade": "dark",
  "caption": "Save this for tomorrow morning.",
  "hashtags": ["discipline", "mindset"]
}
```
Optional: `audio`, `engine`, `face`, `music`, `acting` (how they should perform), `"captions": false`.

### Whose photo?
Every talking photo needs `photo_of`: `me`, `permission` (an adult who agreed to this video) or `not_real` (AI-made,
art, a statue, a pet). Do not use photos of children, or make real people, including celebrities, say things without
their permission. Instagram removes that, and it can cost you the account.

`photos/example-presenter.jpg` is a man who does not exist, made with FLUX.2 klein (Apache 2.0). Use him freely.

## Quote reels
Each post in `queue.json` has:
- `prompts`: one 5-second AI scene per prompt. 2–4 is a good range.
- `quote`: one line per screen, plus an optional `author`
- `caption`, `hashtags`, and an optional `hook_text`

`video.prompt_style` in `config.json` is added to every prompt, so all scenes share one look.
A 3-scene reel costs about $0.75 with the default model, Seedance 1.0 Pro Fast at 1080p.

## Setup
1. **fal.ai** (for quote reels and the paid talking engines; the free engine does not need it): sign up, add a few
   dollars of credit, and create an API key.
2. **Instagram:** Professional account → Meta developer app → Instagram → *API setup with Instagram Login* →
   Generate token, with `instagram_business_basic` and `instagram_business_content_publish`.
   Test it with `IG_ACCESS_TOKEN=... python reelbot.py whoami`.
3. **GitHub:** add `FAL_KEY` and `IG_ACCESS_TOKEN` under **Settings → Secrets and variables → Actions**. Never put
   them in a file. Then read [Public or private](#public-or-private) before you upload photos.
4. Set `edit.handle` in `config.json` to your Instagram name. Until you do, no name is shown.
5. **Music:** `music/dark1.mp3` is an original track made for this bot, free to use. To change it, save another track
   you may use on Instagram in `music/` and set `edit.default_music`. Under a talking photo the music is turned down
   automatically. Instagram's trending sounds cannot be added through the API.

**Actions → Post next reel** posts the first `pending` item once a day. It is set for 13:17 UTC, but GitHub can start
it hours late and may skip a day when it is busy. It does nothing until you add `IG_ACCESS_TOKEN`. Change the `cron` line in
`.github/workflows/post-reel.yml` for another time. Posts are then marked `posted`, or `failed` with the reason.

**Every 50 days**, renew the Instagram token, which lasts 60 days, and update the GitHub secret:
`IG_ACCESS_TOKEN=<current token> python reelbot.py refresh-token`

### Public or private
| | Public repository | Private repository |
|---|---|---|
| Who can see your photos, recordings, scripts and finished videos | everyone | only you and people you invite |
| GitHub's computer | 4 processors, free without limit | 2 processors, about 2,000 free minutes a month |

Secrets such as `FAL_KEY` stay hidden in both. To make a repository private, open **Settings → General → Danger Zone →
Change visibility**. Do it before you upload personal photos: anything that was public may already have been copied.

## Instagram's AI label
The bot turns on Instagram's AI label for every reel, because they all contain realistic AI video. Since December 2026,
Instagram keeps unlabelled realistic AI posts out of Explore and Reels recommendations, and repeat offenders lose
recommendations for the whole account. Instagram says the label itself does not reduce reach.

## Tests
`cd tests && python -m unittest` runs everything against stand-in servers. It is free and posts nothing.

## Built with
- [Ditto](https://github.com/antgroup/ditto-talkinghead) (Ant Group, Apache 2.0, `models/ditto.LICENSE`): the free
  talking engine. `free_engine.py` is a changed and shortened version of it.
- [Chatterbox Turbo](https://github.com/resemble-ai/chatterbox) (Resemble AI, MIT): the natural voices, designed with
  [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache 2.0)
- [Kokoro](https://github.com/hexgrad/kokoro) (Apache 2.0): the simple voices
- [YuNet](https://github.com/ShiqiYu/libfacedetection.train) (`models/face_yunet.LICENSE`): finds faces
