# Server and Docker

`parsi serve` offers the OpenAI audio API on your own computer. Programs that
already use that API work after changing the base URL.

```bash
pip install "parsi-speech[serve]"
parsi serve --port 8000
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")

speech = client.audio.speech.create(model="default", voice="amir", input="سلام دنیا")
speech.write_to_file("salam.mp3")

with open("salam.mp3", "rb") as f:
    print(client.audio.transcriptions.create(model="default", file=f).text)
```

Or with curl:

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "سلام دنیا", "response_format": "wav"}' -o salam.wav
curl http://127.0.0.1:8000/v1/audio/transcriptions -F file=@salam.wav -F response_format=srt
```

## Endpoints

| Endpoint | Options |
|---|---|
| `POST /v1/audio/speech` | `input`, `voice`, `speed`, `response_format` (mp3, opus, flac, wav, pcm), `style` (formal, informal) |
| `POST /v1/audio/transcriptions` | `file`, `model` (default, nava), `response_format` (json, text, srt, vtt, verbose_json), `timestamp_granularities[]` |
| `GET /v1/models`, `GET /v1/audio/voices` | |
| `GET /health` | |

- `voice` is a name from `parsi voices`; write `persian-tts:psd_M12` to pick a speaker.
- OpenAI names such as `alloy` and `whisper-1` mean the default voice and model.
- Interactive documentation is at `/docs`.
- Not supported: streaming audio, `aac` output and languages other than Persian.
- m4a and video files need ffmpeg on the server, which the Docker image does not include.

## Who can use it

The server only answers your own computer by default. `--host 0.0.0.0` opens it
to your network; set a key with `--api-key` or `PARSI_SPEECH_API_KEY` when you
do. For the internet, put it behind a reverse proxy with HTTPS. Uploaded audio
is deleted as soon as it has been read.

## Docker

```bash
docker build -t parsi-speech .
docker run -p 127.0.0.1:8000:8000 -v parsi-models:/models parsi-speech
```

The first start downloads about 340 MB of models into the `parsi-models` volume.
