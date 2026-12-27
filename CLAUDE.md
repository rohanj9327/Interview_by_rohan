# Interview by Rohan: project context

AI mock interviewer for software engineers. Python 3.12, LangGraph, Streamlit, uv.
Used on two machines: an Apple Silicon Mac and a Windows PC. Work happens on `develop`.
`README.md` covers usage, `PLAN.md` the original design.

## Commands

```bash
uv sync                                          # Windows with Avast: add --native-tls
uv run streamlit run app/streamlit_app.py        # http://localhost:8501
uv run interview-sim --topic "Kafka"             # terminal version
uv run pytest                                    # offline, fake LLM
uv run ruff check .
```

## How it fits together

- `graph.py`: parse resume + JD -> gap analysis -> web research -> plan -> coding problems ->
  ask/answer loop -> report. State is in `state.py`, checkpoints in SQLite (pause and continue).
- `session.py`: `InterviewSession`, the only API that the CLI and the UI use.
- `prompts/templates.py`: all prompts. `voice/stt.py`: speech to text. `voice/tts.py`: voice.
- `tests/conftest.py`: `FakeLLM` needs a response for every new structured-output schema.

## Topic interviews

- `InterviewConfig.topic` focuses every question on one topic and makes the resume and JD optional.
  Without a topic both are still required (checked in the UI, the CLI and `session.start`).
- If a resume or JD is given as well, it is background; the questions stay on the topic.
- `nodes/planning.py::_plan_topic` plans these. The model picks the question categories, says
  whether a coding exercise suits the topic ("Auto"), and lists `key_terms`, which go to speech
  recognition through `session.vocabulary()`.
- The general question bank must not leak into topic interviews; `topic_questions()` pads instead.
- The topic is added to `job.title`, so it shows in the sidebar, history and report.

## Speech recognition (Indian English)

- Default model is Whisper `large-v3-turbo` instead of `small.en`, to understand Indian accents
  better. The model comes from `.env`, so **each machine's `.env` must be updated**:
  - Mac: `WHISPER_MODEL=mlx-community/whisper-large-v3-turbo` (`STT_ENGINE=mlx_whisper`)
  - Windows: `WHISPER_MODEL=large-v3-turbo` (`STT_ENGINE=faster_whisper`)
- The first use downloads about 1.6 GB.
- Measured on the Windows PC with 12 clean synthetic Indian-accent clips: `small.en` 1.8% word
  errors, 55/57 key terms, 0.28x the recording length; turbo 1.2%, 57/57, 1.18x. The gain is small
  and turbo is slow on that CPU; go back to `small.en` there if the wait is annoying.
- Tried on the Windows PC and not adopted: turbo with `beam_size=1`. On one real 24 s recording it
  took 10 s instead of 11 s and dropped filler words, which delivery feedback needs. `cpu_threads=8`
  did not help there either (13 s). Timings were noisy; short clips cost about as much as long ones.
- Not done yet: measuring accuracy on more real recordings of the user's voice, and running the
  new model on the Mac.
- `STT_ENGINE=gemini` is an alternative. Its prompt now mentions the accent and technical terms.

## Rules

- Never commit `.env` or API keys. Non-secret settings go in `.env.example`.
- `.env` is separate on each machine and is not synced by git.
- Windows with Avast HTTPS scanning: use `git -c http.sslBackend=schannel ...`. The app itself uses
  the Windows certificate store (`truststore`, in `interview_simulator/__init__.py`).

## Handoff to the Mac (27 Dec 2026)

Topic interviews and the Indian English tuning were first written on the Mac but never pushed.
They were **rebuilt from a description** on the Windows PC, so the Mac probably still has its own
uncommitted version of both. On the Mac, before pulling:

1. Run `git status`, `git stash list` and `git log origin/develop..HEAD` to see what is there.
2. Keep the old work on a branch: `git switch -c mac-local-backup`, then `git add -A`, check that
   no secrets are staged, and `git commit -m "Mac version before sync"`. Don't discard it.
3. `git switch develop && git pull`. If `develop` has unpushed commits, compare before merging.
4. `git diff develop mac-local-backup` and bring over anything the Mac version does better.
5. `uv sync`, then update the Mac's `.env` (see Speech recognition above).
