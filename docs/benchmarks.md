# Benchmarks

Each table comes from a script in `benchmarks/`, and its raw results are in
`benchmarks/results/`.

## Speech recognition

Word error rate after normalizing both the reference and the output, so that
writing differences (digits or words, half-spaces) are not counted as errors.

| Test set | Model | Clips | Word error | Character error | Speed |
|---|---|---|---|---|---|
| FLEURS fa_ir | Shenava (default) | 300 | 12.0% | 4.6% | 34× real time |
| FLEURS fa_ir | Nava | 300 | 8.6% | 2.4% | 2.2× |
| Common Voice 22 | Shenava (default) | 500 | 14.2% | 3.1% | 15× |
| Common Voice 22 | Nava | 500 | 13.7% | 2.9% | 0.8× |

`python benchmarks/asr_bench.py`

## Text-to-speech

100 test sentences are spoken and then transcribed by Shenava. A lower
character error rate means clearer speech. This measures whether words can be
understood, not whether the voice sounds natural.

| Voice | espeak-ng, raw text | espeak-ng, our normalized text | parsi-speech |
|---|---|---|---|
| `persian-tts` | 45.1% | 13.0% | 12.8% |
| `amir` | 50.7% | 22.2% | 22.0% |

`python benchmarks/tts_bench.py` (needs espeak-ng, for the comparison only)

## Phonemes

On the 400 sentences of SentenceBench, the default model has a phoneme error
rate of 3.2%. `python benchmarks/g2p_bench.py`
