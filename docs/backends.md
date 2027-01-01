# Add a model

1. **Check the model page** on Hugging Face: license, input (Persian script or
   phonemes) and how inference works. Add it to `MODELS.md`. Models whose
   license forbids commercial use can only be optional extras.
2. **Register it** in `src/parsi_speech/models.py` with a fixed revision and the
   sha256 of every file.
3. **Write the backend** in `src/parsi_speech/tts/` or `src/parsi_speech/asr/`,
   following the protocol in `base.py`. Import heavy packages inside `load()`,
   never at the top of the file.
4. **Connect it**: a voice goes in `VOICES` and `_FACTORIES` in
   `tts/pipeline.py`, a recognizer in `Recognizer` in `asr/pipeline.py`.
5. **Test it** with one fixed sentence.

A voice can also live in your own code:

```python
from parsi_speech.tts.pipeline import VoiceInfo, register_voice

register_voice(VoiceInfo("my-voice", "custom", "MIT"), MyVoice)
```

`MyVoice()` needs `name`, `sample_rate`, `supports_cloning`, an `input_type`
(`"script"` for Persian text, `"repr1"` or `"phonemes"`) and
`synthesize(text, voice, speed, reference)`, which returns float32 samples.
