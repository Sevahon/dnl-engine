# dnl-engine

Fast, one-command pipeline that turns a video file into a ready-to-play **clip package for Dub Night Live** (a Roblox dubbing game), with full dialogue coverage and per-character line assignment.

## What it does

1. Copies the source video (never modifies it) and extracts 16 kHz mono audio.
2. Runs **demucs** (vocal/instrumental separation) and **faster-whisper** (transcription, VAD disabled so music is not cut) **in parallel**.
3. Clones speakers by median **F0** (autocorrelation over the isolated vocal stem) with k-means.
4. Emits one line per whisper segment, assigns each line to a character, and generates:
   - `clip.webm` (VP9 640x360 30fps + Opus 48 kHz stereo)
   - `backing.ogg` (instrumental stem), `room.ogg` (synthesized room tone)
   - PIL-generated character portraits
   - `clip.json` (game format) + `lines.srt`
5. Validates: line ordering, overlap, character ids, coverage, and last-line-vs-duration.

## Usage

```bash
python pipeline.py "C:/path/to/video.mp4" \
  --slug my-clip \
  --chars "CHAR_A,CHAR_B" \
  --lang es --tags music --age 16+ \
  --title "My Clip"
```

Options: `--model` (whisper size, default `medium`), `--k` (number of speakers), `--cut SECONDS` (trim sources longer than the game's 210 s limit), `--out` (clips root), `--force`.

`--chars` must be ordered by ascending vocal pitch (lowest first); the pipeline maps F0 clusters to names in that order.

## Requirements

- Python 3.12 virtualenv with: `torch`, `torchaudio`, `demucs`, `faster-whisper`, `pillow`, `soundfile`, `numpy`
- `ffmpeg` and `ffprobe` on PATH
- Optional: NVIDIA GPU + CUDA torch build (demucs runs on GPU automatically when available)

## Notes

- Whisper `vad_filter` must stay **off** for music/singing content — VAD truncates sung passages and leaves large parts of the timeline undubbed.
- Speech-to-text of sung lyrics is imperfect; for known songs, align line text with the official lyrics afterwards (edit `clip.json`).
- The game validates `tags` against a curated list and caps `duration_ms` at 210000.

## License

MIT