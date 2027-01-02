# listenflow-fastest-whisper


`listenflow-fastest-whisper` is the standalone distribution for
`listenflow.fastest_whisper`. The engine builds Whisper large-v3 from a local
Hugging Face checkpoint. It uses TensorRT on NVIDIA GPUs and OpenVINO on
CPUs, Intel GPUs and Intel NPUs. The wheel includes both native backends.
Supply the weights locally. The engine reads the checkpoint directly without
an ONNX conversion and caches TensorRT engines through tensoracle.
`FastestWhisperEngine` implements the listenflow
stream contract and transcribes all 100 language codes supported by large-v3.

## Install

Requires Python 3.12 or 3.13 on Linux x86_64 or native Windows x86_64. Under
WSL2, follow the Linux instructions and use the Linux wheel. On native Windows,
install the [Microsoft Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170)
for x64.

### CPU, Intel GPU or Intel NPU

Use the CPU on Linux or native Windows x86_64. Intel GPU and NPU inference
requires native Windows x86_64. Install the OpenVINO extra for any of
these devices:

```console
pip install "listenflow-fastest-whisper[openvino]"
```

The extra installs the OpenVINO runtime selected by `tensoracle[openvino]`.
CPU inference needs no accelerator driver. On native Windows, install the
Intel graphics driver for an Intel GPU or the Intel NPU driver for an NPU.
On Meteor Lake and Arrow Lake processors, use NPU driver 2565 or later. The
driver number is the last part of the version that Device Manager shows, such
as 4778 in 32.0.100.4778. Models may fail to run on older drivers, because the
engine compiles them with the compiler bundled in OpenVINO.
These devices work independently of NVIDIA drivers and TensorRT. To use
both backends in one environment, keep the extra and complete the NVIDIA
setup below.

For CPU transcription, set `device="cpu", precision="fp32"` in the
[engine example](#use-the-engine). See [device selection](#choose-the-inference-device)
for the supported operating systems, device indices and precisions.

### NVIDIA GPU

For NVIDIA inference alone, install the base package:

```console
pip install listenflow-fastest-whisper
```

The supported NVIDIA GPU targets are sm86, sm89 and sm120.
For CUDA inference, both platforms require an NVIDIA driver compatible with CUDA 13 and TensorRT
**11.2.1.2 or newer in the 11.x series**. The minimum matches the SDK version
used for this build. The wheel links the CUDA runtime statically, so you can
skip the CUDA Toolkit.

#### Linux (including WSL2)

On Ubuntu or Debian, register the NVIDIA CUDA network apt repository for your
OS using the [NVIDIA installation instructions](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-debian.html#installation-steps).
Complete the repository/keyring setup and omit the CUDA Toolkit installation.
Install the runtime libraries, including the matching builder resources:

```console
sudo apt-get update
sudo apt-get install tensorrt-libs
dpkg-query -W libnvinfer11
```

Check that the version of `libnvinfer11` meets the minimum above.

#### Native Windows

Download the [NVIDIA TensorRT ZIP for Windows x64](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-zip.html)
for CUDA 13 and extract the entire archive. Keep `nvinfer_11.dll` and the
matching `nvinfer_builder_resource*_11.dll` files together in the extracted
`bin` directory. In PowerShell, add that directory to `PATH` before starting
Python. Replace the path below with the full path to your `bin` directory:

```powershell
$env:PATH = "C:\TensorRT-11.2.1.2\bin;$env:PATH"
```

### Runtime dependencies

The package installs listenflow core (`listenflow>=0.24.0`) and tensoracle
(`tensoracle>=3.11.0`) from PyPI. The tensoracle lower bound tracks the version
used for the native build and GPU verification. If an upstream minor release
breaks compatibility, its error signals that this package needs an update.
Each backend loads the common library and its own adapter from the tensoracle
wheel. For NVIDIA inference on Linux, the host loader supplies
`libnvinfer.so.11`.

For NVIDIA inference on Windows, the engine imports `tensoracle.tensorrt`
before loading its native extension. Tensoracle first looks for `nvinfer_11.dll` in the default DLL search
directories, including those registered with `os.add_dll_directory()`. If that
load fails, it tries the standard Windows search, including `PATH`. Only if both
loads fail does it try the optional `tensorrt_libs` package. Tensoracle then
loads all matching builder resource DLLs from the selected runtime's directory.
If it finds none there, the import fails without trying another runtime.
To check the path and version of the selected runtime, run:

```powershell
python -c "import tensoracle.tensorrt as trt; print(trt.tensorrt_runtime())"
```

Each backend has its own C ABI library and nanobind extension.
The TensorRT library embeds the fp16 decoder's fc1 plugin and its sm86, sm89,
and sm120 cubins. Runtime installation needs no C++ headers, Triton, or producer
tools.

## Use the engine

Import this module explicitly with `import listenflow.fastest_whisper` or
`from listenflow.fastest_whisper import FastestWhisperEngine`. It is absent from
listenflow core's module table, so `import listenflow` alone followed by
`listenflow.fastest_whisper` attribute access raises `AttributeError`.

Provision a local Hugging Face large-v3 checkpoint directory and pass its absolute
path through `OfflineModelDirectorySource`. The checkpoint directory contains
`config.json`, `tokenizer.json`, and either `model.safetensors` or the fp32
safetensors shards and `model.safetensors.index.fp32.json`. The implementation
reads layer counts, widths, mel bins, positions, and vocabulary size from
`config.json`. When every fp32 shard named by the index is present, it uses the
shards in preference to `model.safetensors`. When a shard is absent, it ignores
the index and uses `model.safetensors` if that file is present.

`listenflow.fastest_whisper.CHECKPOINT_FILES` names the files to place for a
checkpoint whose weights are in one file: `("config.json", "model.safetensors",
"tokenizer.json")`. An application that downloads the checkpoint can fetch exactly
these files into one directory; choosing the source repository and revision stays
with the application, and `prepare()` reports a missing file with its path.

```python
from collections.abc import AsyncIterator
from contextlib import aclosing

from listenflow import Final, OfflineModelDirectorySource
from listenflow.fastest_whisper import FastestWhisperEngine


async def transcribe(
    checkpoint_directory: str,
    pcm_chunks: AsyncIterator[bytes],
) -> None:
    engine = FastestWhisperEngine(
        model_source=OfflineModelDirectorySource(directory_path=checkpoint_directory),
        precision="fp16",
        device=0,
        language="en",
    )
    async with engine:
        async with aclosing(engine.stream(pcm_chunks)) as events:
            async for event in events:
                if isinstance(event, Final):
                    print(event.utterance_id, event.ts_offset_s, event.text)
```

The caller supplies 16 kHz mono PCM chunks in the selected input format. The
[engine contract](#engine-contract) describes preparation, closure, language,
errors, and TensorRT engine reuse.

## Engine contract

`FastestWhisperEngine` is the listenflow-facing entry point. Construct it with an
`OfflineModelDirectorySource`, a required precision (`fp32`, `fp16`, `fp8`, or `int8`), an optional
inference device, and a required language argument: a supported language code
such as `en`, `ja`, or `yue`, a list such as `["ja", "en"]` to detect only among
those languages, or `None` for automatic detection among all large-v3 languages.
An optional `initial_prompt` supplies text hints for recognition. It accepts 16 kHz mono
PCM in s16le by default or little-endian f32 when `input_format=EngineInputFormat.PCM_F32`.
`boundary_settings` defaults to `UtteranceBoundarySettings()`.

### Choose the inference device

Set `device` and `precision` together when constructing the engine. The default
device is `"cuda"`. For GPUs, `engine.device` includes the index, which defaults to zero.
For example, `device=1` and `device="cuda:1"` both select the second NVIDIA GPU.

| Device | Host | Precision |
| --- | --- | --- |
| `"cuda"`, `"cuda:N"` or integer `N` | Linux or native Windows x86_64 | fp32, fp16, fp8 |
| `"cpu"` | Linux or native Windows x86_64 | fp32, int8 |
| `"intel-gpu"` or `"intel-gpu:N"` | Native Windows x86_64 | fp32, fp16, int8 |
| `"intel-npu"` | Native Windows x86_64 | fp16 |

For CPU inference, `cpu_threads` accepts a positive integer to cap the thread count.
The default (`None`) leaves the limit to the runtime. The CPU draft decoder also accepts this limit.
For example, use `device="cpu", precision="fp32", cpu_threads=4`. With `cpu_threads=1`,
`prepare()` opens the models one after another; otherwise it opens two at a time,
which is usually faster but uses more memory while it compiles fp32 models for the first time.

`int8` stores the linear-layer weights as 8-bit integers, compressed from the same
checkpoint when the model opens. See [int8 speed and memory](#int8-speed-and-memory)
and [accuracy](#int8-on-cpu-and-intel-gpu).

### Use a draft decoder on Intel NPU

For utterances of up to 30 seconds on native Windows x86-64, a small decoder on the CPU can
propose several tokens at once. The large-v3 decoder on the NPU checks the
proposals in its 12-token window. It determines every output token and score.
The two decoders use the same encoded audio. With or without a draft, NPU
greedy decoding checks each token in the same row of a 12-token window.
fp16 rounding on the NPU depends on that row, so both paths round alike and
choose the same tokens. See [the measured times](#draft-decoder-on-intel-npu).

```python
from listenflow import OfflineModelDirectorySource
from listenflow.fastest_whisper import FastestWhisperEngine

engine = FastestWhisperEngine(
    model_source=OfflineModelDirectorySource(directory_path=r"C:\models\whisper-large-v3"),
    draft_model_source=OfflineModelDirectorySource(directory_path=r"C:\models\distil-large-v3.5"),
    device="intel-npu",
    precision="fp16",
    cpu_threads=4,
    language="en",
    beam_size=1,
    temperature=0.0,
)
```

Place `config.json` and `model.safetensors` in the draft directory. The package
exports their names as `DRAFT_CHECKPOINT_FILES`. The engine reads the decoder
weights from one file and uses the main tokenizer. You can use a full checkpoint
or keep just the `model.decoder.*` tensors. Examples include
[distil-whisper/distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5) (English, MIT)
and [kotoba-tech/kotoba-whisper-v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) (Japanese, Apache-2.0).
Choose a draft for the spoken language. A poor match can make decoding slower.

The draft must share large-v3's token IDs, vocabulary size, hidden width,
attention head count, feed-forward width and target position count. It must
tie the output projection to the token embeddings. The layer count may differ.
Check the token ID mapping when choosing a model. The two files cannot establish
that mapping. `prepare()` reports missing files and incompatible dimensions.

The CPU runs the draft with int8 linear weights and fp32 compute. `cpu_threads` limits
its threads. Drafting applies only to greedy attempts at temperature zero.
Sampling retries, beam search (`beam_size >= 2`) and timestamped decoding of
utterances longer than 30 seconds follow the regular path. Leave
`draft_model_source` at its default of `None` for ordinary decoding.
Other devices reject a draft source, and an NPU without a draft rejects a
CPU thread limit.

### Sampling and retries

At a positive temperature the engine samples `best_of` candidates, five by default.
The CPU advances all candidates in a single decoder inference per step. Intel GPUs
and Intel NPUs advance one candidate at a time. The default quality checks can
also retry correct text in scripts that use several bytes per
character, such as Thai, because its compression ratio can exceed 2.4. Pass
`temperature=0.0` to decode each utterance once, or a smaller `best_of` to shorten
each retry. The table of decoding arguments below lists the defaults.

`prepare()` loads only the selected runtime. If it is unavailable, the engine raises
`EnvironmentUnavailableError` with installation instructions. For CPU and Intel devices
the installation command is `pip install "listenflow-fastest-whisper[openvino]"`.
The engine never switches devices automatically. To use two devices in one
process, construct one engine per device.

The standalone transcription functions always use NVIDIA GPU 0.

### CPU speed and memory

We timed the engine with `device="cpu", precision="fp32", cpu_threads=8` on eight
cores of an AMD Ryzen Threadripper PRO 3995WX under native Windows 11, with
Python 3.12 and OpenVINO 2026.5.1. The recording is 11.7 seconds of English speech.

| Measurement | Result |
| --- | --- |
| `prepare()` without a saved model | 17.8 seconds (two runs) |
| `prepare()` with a saved model | 8.5 seconds (two runs) |
| Transcription without retries | 10.0 seconds (median of 18; range 9.8–10.1) |
| Peak committed host memory without a saved model | 11.6 GB (two runs) |
| Peak committed host memory with a saved model | 8.6 GB (two runs) |

The first `prepare()` compiles and saves the model. Later runs load it. These runs
used the default settings, and each started in a fresh process. In a separate
test, forcing one retry with five candidates raised the transcription time of the
same recording to 19.9–20.3 seconds (three runs). Speed depends on the CPU and on
other work running on the host.

### Short utterances on Intel devices

We timed the engine on one PC with an Intel Core Ultra 5 235 under native Windows
11, with no other workload, using Python 3.12 and OpenVINO 2026.5.1. The clips are
English speech. Each value is the median time from passing an utterance to receiving
its text, with a loaded model and `language="en"`.

| Clip length | Intel GPU (integrated), fp16 | Intel NPU, fp16 | CPU, fp32, `cpu_threads=4` |
| ---: | ---: | ---: | ---: |
| 0.9 seconds | 0.7 seconds | 0.7 seconds | 1.6 seconds |
| 1.9 seconds | 0.9 seconds | 1.0 seconds | 1.9 seconds |
| 3.9 seconds | 1.1 seconds | 1.4 seconds | 2.2 seconds |
| 8.3 seconds | 3.5 seconds | 3.7 seconds | 8.5 seconds |

The same clips with a 31-token `initial_prompt`:

| Clip length | Intel GPU (integrated), fp16 | Intel NPU, fp16 | CPU, fp32, `cpu_threads=4` |
| ---: | ---: | ---: | ---: |
| 0.9 seconds | 0.7 seconds | 0.9 seconds | 1.7 seconds |
| 1.9 seconds | 0.9 seconds | 1.2 seconds | 2.0 seconds |
| 3.9 seconds | 1.1 seconds | 1.5 seconds | 2.3 seconds |
| 8.3 seconds | 3.5 seconds | 3.8 seconds | 8.6 seconds |

The medians cover 8 runs per clip on the GPU and NPU, and 4 on the CPU. For
utterances of up to 4.9 seconds the encoder computes the first five seconds of its
30-second window in full and one in ten positions of the silent remainder, which
takes 0.5 seconds on the GPU, 0.4 on the NPU and 1.3 on the CPU. Longer utterances use
the whole window: 2.0, 1.4 and 5.6 seconds. Peak committed host memory, including
`prepare()` without a saved model, was 10.6 GB on the GPU and 10.7 GB on the NPU. For
the CPU, see [CPU speed and memory](#cpu-speed-and-memory).

The shortened window left the error rate unchanged within measurement noise. In the
official implementation with the same computation, at temperature 0, the difference
was -0.03 percentage points of WER over 1,079 English recordings (LibriSpeech
dev-clean) and +0.04 points of CER over 1,200 Japanese recordings (Common Voice 17),
all shorter than 4.9 seconds. Shifting the audio by 10 ms changed the rates by +0.04
and -0.04 points.

### Draft decoder on Intel NPU

We timed the same clips on the same PC in a separate run, with and without
`distil-whisper/distil-large-v3.5` as the
[draft decoder](#use-a-draft-decoder-on-intel-npu) and with `cpu_threads=4`. Each
value is the median of four runs at temperature 0.

| Clip length | No draft | Draft | No draft, 31-token `initial_prompt` | Draft, 31-token `initial_prompt` |
| ---: | ---: | ---: | ---: | ---: |
| 0.9 seconds | 0.76 seconds | 0.67 seconds | 0.91 seconds | 0.81 seconds |
| 1.9 seconds | 1.05 seconds | 0.69 seconds | 1.19 seconds | 0.82 seconds |
| 3.9 seconds | 1.40 seconds | 0.78 seconds | 1.53 seconds | 0.83 seconds |
| 8.3 seconds | 3.66 seconds | 1.98 seconds | 3.80 seconds | 2.09 seconds |

The draft left the text, the tokens and their average log probability unchanged on
all 280 recordings we compared. The values are mean times per recording:

| Language | Draft | Length | Recordings | No draft | Draft |
| --- | --- | --- | ---: | ---: | ---: |
| English (`en`) | distil-large-v3.5 | 1.6-4.9 seconds | 100 | 1.43 seconds | 0.80 seconds |
| English (`en`), 31-token `initial_prompt` | distil-large-v3.5 | 1.6-4.8 seconds | 30 | 1.47 seconds | 0.92 seconds |
| English (`en`) | distil-large-v3.5 | 6.1-13.1 seconds | 25 | 3.42 seconds | 2.04 seconds |
| Japanese (`ja`) | kotoba-whisper-v2.0 | 2.2-4.9 seconds | 100 | 1.34 seconds | 0.74 seconds |
| Japanese (`ja`) | kotoba-whisper-v2.0 | 7.8-18.5 seconds | 25 | 5.39 seconds | 2.43 seconds |

With the large-v3 models saved, `prepare()` took 12 seconds the first time it built
the draft. The process committed 5.3 GB after the run with a draft and 5.2 GB
without one.

### int8 speed and memory

We timed one 11.7-second English recording on the Core Ultra 5 235 PC above, with no
other workload. CPU runs used `cpu_threads=4`. Each time is the median of five
utterances after the first, with a loaded model. The CPU `prepare()` times are the
means of two runs.

| Device | Precision | Transcription | Peak resident memory | Saved model | `prepare()` without / with a saved model |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | fp32 | 9.50 seconds | 16.3 GB | 6.31 GB | 21.2 / 5.1 seconds |
| CPU | int8 | 4.94 seconds | 4.8 GB | 1.91 GB | 12.3 / 8.1 seconds |
| Intel GPU (integrated) | fp16 | 3.98 seconds | 16.8 GB | 6.46 GB | 40.3 / 14.0 seconds |
| Intel GPU (integrated) | int8 | 3.67 seconds | 10.9 GB | 3.54 GB | 46.8 / 27.0 seconds |

On the CPU, int8 also quantizes the activations while it runs. The gain depends on the
processor's integer dot-product (VNNI) instructions; a CPU without them saves memory
but gains little speed. Loading a saved int8 model takes longer than loading a
floating-point one because the weights are compressed again. Resident memory includes
the mapped model files, so it is not comparable with the committed memory above.

### NVIDIA preparation

On NVIDIA GPUs, `prepare()` checks CUDA, TensorRT, the device number, and GPU generation, loads or
builds the mel, encoder, and decoder TensorRT engines, and runs a trial inference.
When no TensorRT runtime can be loaded, it raises `EnvironmentUnavailableError` with
installation instructions and the supported version range.
FP8 requires sm89 or sm120; selecting it on sm86 raises an environment error
that offers fp32 and fp16. Its linear inputs and weights use E4M3 Q/DQ, while
KV cache, logits and surrounding operations retain fp16 types. The package
includes activation scales calibrated on the official large-v3 weights with
English speech and multilingual FLEURS validation speech; preparation does not
run calibration. See
[accuracy by language](#accuracy-by-language) for measured precision differences.
Weight variants are accepted, but their accuracy with these scales has not been
established.
Changes to these scales or the FP8 graph invalidate saved FP8 engines automatically.
Call it before reading
`stream()`, or use `async with engine` to prepare and release the model automatically.
`stream()` yields listenflow transcript events. `health()` reports `state`, `busy`,
`last_progress_monotonic_s`, stream counters, and hint application. One instance
runs on one event loop and accepts one active stream at a time.

The constructor accepts these decoding keyword arguments:

| Argument | Default | Effect |
| --- | --- | --- |
| `beam_size` | `1` | Candidate beam width at temperature zero; 1 uses greedy decoding. |
| `temperature` | `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)` | A single temperature or a sequence tried in order when quality checks fail. |
| `best_of` | `5` | Number of sampled candidates at positive temperatures. |
| `compression_ratio_threshold` | `2.4` | Retry when text exceeds this compression ratio; `None` disables this check. |
| `logprob_threshold` | `-1.0` | Retry below this average log probability; `None` disables this check. |
| `no_speech_threshold` | `0.6` | End retries for probable silence with low log probability and skip silent long-form windows; `None` disables this check. |

For example, `beam_size=2, temperature=(0.0, 0.4), best_of=3` first uses a beam
of two candidates, then samples three candidates at temperature 0.4 if quality
checks fail. `temperature=0.0` selects one attempt without retries. Beam width
and `best_of` must be positive integers, excluding bool. Temperatures must be
finite nonnegative numbers, excluding bool; a temperature sequence must be
nonempty. Use a numeric sequence such as a list or tuple; text, bytes, dict,
set, and generator values are rejected. Thresholds accept finite numbers,
excluding bool, or `None`.
Invalid decoding settings raise `ConfigurationError` during construction,
before `prepare()` or GPU access. The engine copies the temperature sequence
at construction and uses the selected settings for every utterance and stream,
including all three precisions, long utterances, and recognition with `initial_prompt`.

The engine constructor also accepts these phrase and repetition rejection settings:

| Argument | Default | Effect |
| --- | --- | --- |
| `reject_phrases` | `[]` | A list of strings identifying phrases to reject during decoding. |
| `reject_repetition` | `False` | Reject consecutive repetitions of the same token sequence at the generated tail. |
| `on_rejected_exhausted` | `"pass"` | Emit the last rejected attempt's text after retries are exhausted; `"drop"` suppresses that window's text instead. Silence is handled before either choice. |
| `phrase_hit_no_speech` | `True` | Treat a phrase-rejected window as silence when its no-speech probability exceeds `no_speech_threshold`, without requiring low average log probability. |

The engine copies the phrase list at construction and uses these settings for
every utterance and stream; callers do not change them per recognition call.
With `reject_phrases=[]` and `reject_repetition=False`, rejection is disabled and
the engine preserves its existing output selection.

Phrase matching normalizes both text and phrases by lowercasing, removing Unicode
punctuation, collapsing consecutive whitespace to one space, and trimming surrounding
whitespace. A match must start and end at word boundaries. Word characters are
letters, numbers, underscores, and Unicode combining marks; other characters and
the ends of the text form boundaries. During generation, a phrase matches only
after its following boundary is confirmed. For example, `DON’T forget to subscribe`
matches `don't forget to subscribe`; `foo,bar` becomes `foobar`, and `go` does not
match `going`. The engine does not segment text into words for languages that do
not use spaces between words.

Invalid rejection settings raise `ConfigurationError` during construction, before
`prepare()` or GPU access: `reject_phrases` must be a list of strings, each phrase
must remain nonempty after normalization, `reject_repetition` and
`phrase_hit_no_speech` must be booleans, and `on_rejected_exhausted` must be
`"pass"` or `"drop"`.

Each candidate stops generating when a phrase or repetition match is confirmed,
but remains in the existing candidate ranking. If the selected candidate is
rejected, the engine first applies the silence rules to that window, then retries
at the next temperature if the window is not silent. This also applies with
`beam_size` greater than one. The temperature sequence determines the retry count;
there is no separate limit. After the last rejected, nonsilent attempt, the engine
uses `on_rejected_exhausted`. If the last attempt fails only the compression-ratio
or average-log-probability check, the engine retains the official implementation's
behavior regardless of this setting. With `phrase_hit_no_speech=False` or
`no_speech_threshold=None`, the engine uses the standard silence rule. An empty
phrase list makes `phrase_hit_no_speech` have no effect on output. A window treated
as silence by either rule leaves the context for the next window unchanged.

Call `await engine.aclose()` when finished to return its TensorRT execution contexts,
CUDA graphs, streams, engines, and runtimes. When stopping a stream early, close the returned
iterator explicitly with `await stream.aclose()` or `contextlib.aclosing`. Caller
cancellation, iterator closure, and engine closure stop decoding before the next
token and wait for the current native operation to finish.

`capabilities.languages` is a `frozenset` of the 100 supported language codes, and
`capabilities.auto_language` is `True`. Pass the lowercase language code by itself.
Use ISO 639-1 codes where available and ISO 639-3 codes otherwise. Use `jv` for
Javanese. Automatic detection uses the same codes.

An unsupported language string raises `UnsupportedLanguageError`, a
`ConfigurationError`, during construction. This applies to both a single code and
each item in a language list. The error suggests the accepted code when it can
identify a supported language, such as `en` for `English` or `jv` for `jw`.
For an unknown language such as `xx`, the error lists the accepted codes.
An empty language list, non-string list items, and language values other than
a string, list, or `None` raise listenflow's `ConfigurationError` before `prepare()`.
Other invalid settings also raise `ConfigurationError` before recognition.
Environment or model-load failures raise `EnvironmentUnavailableError`; native
recognition failures raise `InferenceError`.
Mapped failures preserve their original exception in `__cause__`.

`prepare()` captures CUDA graphs for all supported decoder history lengths.
The first utterance and the first longer utterance can then reuse those graphs
and finish in about the same time as later repetitions of the same audio.

We timed `await engine.prepare()` for large-v3 on an NVIDIA RTX PRO 4000 Blackwell
(sm120, 24 GB), driver 616.92, TensorRT 11.4.0, Python 3.13.15, and Linux x86_64
under WSL2, using the checkpoint revision listed below. Each run started in a
fresh process and included warmup. We measured each configuration once except
for loading saved fp16 engines, where the table shows the range of three runs.
These runs used `temperature=0.0`. The default temperature retries also load a
sampling decoder; one run that loaded all saved fp16 engines took 21.0 seconds.

| Precision | No saved TensorRT engines (build and warmup) | Saved engines (load and warmup) |
| --- | --- | --- |
| fp16 | 123.8 seconds | 8.3–14.6 seconds (three runs) |
| fp8 | 122.5 seconds | 5.9 seconds |
| fp32 | 136.7 seconds | 18.7 seconds |

Loading time depends on the checkpoint storage, host, GPU, and TensorRT version.

Building the engines also needs much more host memory than loading saved ones.
On native Windows with an NVIDIA GeForce RTX 4090 (sm89), single runs that
prepared large-v3 and transcribed speech with `temperature=0.0` reached these
peaks of committed host memory:

| Precision | No saved TensorRT engines | Saved engines |
| --- | --- | --- |
| fp16 | 12.2 GB | 8.1 GB |
| fp8 | 10.6 GB | 5.5 GB |
| fp32 | 21.2 GB | 15.4 GB |

Temperature retries, which the default settings enable, need more memory because
they add a sampling decoder. These single runs used the same GPU model and
transcribed speech after preparation:

- fp16 with `temperature=(0.0, 0.2, 0.4)` and no saved engines: the application
  and its engine process together reached 14.1 GB of committed host memory, and
  total memory use on the GPU reached 7.0 GB.
- fp32 with the default settings and all engines except the sampling decoder
  already saved: 25.7 GB of committed host memory, and 18.3 GB of total memory
  use on the GPU.

If memory runs out during a build, free enough memory and prepare the engine
again. An incomplete engine file is rebuilt automatically.

With an explicit language code, the model transcribes in that language without
language detection. A one-element list, such as `["ja"]`, behaves the same as
passing that code as a string. With two or more codes, such as `language=["ja", "en"]`,
the model detects each closed utterance's language only among the listed codes
and transcribes in the chosen language. With `language=None`, it detects the language
of each closed utterance and transcribes in the detected language, including non-English languages.
An utterance longer than 30 seconds uses timestamp windowing and yields one
`Final` per text segment. Language detection runs for each window of a long
utterance, using the listed candidates when supplied.

Tensoracle stores the mel, encoder, and decoder engines under
`$XDG_CACHE_HOME/tensoracle/v3/`, or `~/.cache/tensoracle/v3/` when
`XDG_CACHE_HOME` is unset. The constructor has no cache
path argument. When a saved engine is corrupt or its build conditions no longer
match, `prepare()` automatically rebuilds that engine and continues. Upgrading this
package keeps the saved engines unless the new version changes something they are
built from, such as a model graph or the fp16 decoder's kernels. There is no
caller setting for rebuilding engines. If rebuilding fails or the rebuilt engine
cannot be opened, `prepare()` raises `EnvironmentUnavailableError` and preserves the
underlying error in `__cause__`.

### Rejection and no-speech records

An exhausted rejected window produces a `"rejection"` record in listenflow's
`Final.metadata`. A phrase-rejected window treated as silence carries this record
alongside its `"no_speech"` record.
Each record is a tuple of `(key, value)` pairs; `dict(record)` provides named
access to its values.

| Key | Value | Meaning |
| --- | --- | --- |
| `type` | `"rejection"` | Identifies a rejected-window record from this engine. |
| `outcome` | `"passed"`, `"dropped"`, or `"no_speech"` | `"passed"`: rejected text was emitted. `"dropped"`: its output was suppressed after exhausting retries. `"no_speech"`: the phrase-rejected window was treated as silence. |
| `reason` | `"phrase"` or `"repetition"` | The reason the selected attempt was rejected. |
| `phrase` | `str` or `None` | The matching phrase exactly as supplied in `reject_phrases`, preserving its case and punctuation; a `str` subclass such as a `StrEnum` member is returned as a plain `str`. `None` for repetition. |
| `text` | `str` | The last rejected attempt's text when generation stopped, retained even when its output is dropped or treated as silence. |
| `temperature` | `float` | The last rejected attempt's decoding temperature. |
| `window` | `int` | The window's zero-based index within its utterance. |
| `window_start_s`, `window_end_s` | `float` | The window's start and end in seconds from the utterance's start. |

Each window skipped as silence carries one record with exactly four keys.
`type` is `"no_speech"`. `window`, `window_start_s`, and `window_end_s` use the
same coordinates as rejection records. This applies with or without phrase or
repetition rejection enabled.

`Final.utterance_id` identifies the utterance and records follow window order.
A window with text segments attaches its rejection record to the first text
`Final`. A window with records and no visible text emits one `Final` with empty
text. Its `ts_offset_s` is the utterance's start plus `window_start_s`.
Listenflow's `transcribe()` and `transcribe_utterance()` preserve these events.
Inspect `final.text` before displaying recognized words.

A rejected attempt followed by a successful retry produces no rejection record.
A window without visible text or records produces no `Final`.

## Accuracy by language

### NVIDIA GPUs

The fp16 and fp8 comparisons use the FLEURS test split at dataset revision
`70bb2e84b976b7e960aa89f1c648e09c59f894dd` and `openai/whisper-large-v3` at
checkpoint revision `06f233fe06e710322aca913c1bc4249a0d71fce1`, on an NVIDIA
RTX PRO 4000 Blackwell (sm120, 24 GB). All 6,085 test utterances across these
nine languages were decoded at each precision with an explicit language, no
initial prompt, the default decoding settings, and a fixed seed per utterance.

Runs kept the default temperature retry sequence. Each comparison below selects
the utterances for which both fp32 and the compared precision used only
temperature 0, across all windows. Each precision comparison has its own matched
subset, so its utterance count and fp32 baseline can differ from the other table.
Utterances with higher-temperature attempts are recorded separately because
sampling introduces variation.

Rates are percentages of total edit errors divided by total reference units.
CER counts characters; WER counts words. Text uses the official Whisper
`EnglishTextNormalizer` for English and `BasicTextNormalizer` for the other
languages; CER also removes whitespace after normalization. Deltas are percentage
points relative to fp32 on the same subset, calculated before rounding.

#### fp16 compared with fp32

| Language | Unit | Utterances | fp32 | fp16 | Delta (points) |
| --- | --- | ---: | ---: | ---: | ---: |
| English (`en`) | WER | 647 | 4.032% | 4.046% | +0.014 |
| Japanese (`ja`) | CER | 649 | 4.579% | 4.579% | +0.000 |
| Chinese (`zh`) | CER | 945 | 8.004% | 7.996% | -0.008 |
| Cantonese (`yue`) | CER | 811 | 21.007% | 21.027% | +0.021 |
| Korean (`ko`) | CER | 382 | 4.904% | 4.904% | +0.000 |
| Russian (`ru`) | WER | 775 | 4.979% | 4.979% | +0.000 |
| Arabic (`ar`) | WER | 427 | 14.590% | 14.603% | +0.012 |
| Hindi (`hi`) | WER | 398 | 17.275% | 17.304% | +0.029 |
| Thai (`th`) | CER | 964 | 8.106% | 8.085% | -0.020 |

Each language stays within the fp16 limit of fp32 plus 0.05 percentage points
on these matched subsets.

#### fp8 compared with fp32

| Language | Unit | Utterances | fp32 | fp8 | Delta (points) |
| --- | --- | ---: | ---: | ---: | ---: |
| English (`en`) | WER | 647 | 4.032% | 4.115% | +0.082 |
| Japanese (`ja`) | CER | 649 | 4.579% | 4.499% | -0.080 |
| Chinese (`zh`) | CER | 945 | 8.004% | 7.920% | -0.084 |
| Cantonese (`yue`) | CER | 807 | 21.035% | 21.255% | +0.221 |
| Korean (`ko`) | CER | 382 | 4.904% | 4.610% | -0.294 |
| Russian (`ru`) | WER | 775 | 4.979% | 4.986% | +0.007 |
| Arabic (`ar`) | WER | 427 | 14.590% | 14.676% | +0.085 |
| Hindi (`hi`) | WER | 400 | 17.475% | 17.212% | -0.264 |
| Thai (`th`) | CER | 957 | 8.099% | 8.151% | +0.052 |

FP8 rates are reported without a pass/fail threshold. The shipped activation
scales were calibrated on English speech and on FLEURS validation speech in the
nine languages above; the test split measured here was not used for calibration.
FP8 stays within 0.3 percentage points of fp32 for every listed language.

### CPU compared with the official implementation

We compared CPU fp32 with the official openai-whisper 20250625, which ran the
official large-v3 checkpoint in fp32 on the CPU. Both transcribed the same 200
utterances per language from the FLEURS test split above, with an explicit
language, the default decoding settings, and a fixed seed per utterance. Neither
retried any of these utterances at a higher temperature.

| Language | Unit | Utterances | openai-whisper fp32 | CPU fp32 |
| --- | --- | ---: | ---: | ---: |
| English (`en`) | WER | 200 | 4.435% | 4.435% |
| Japanese (`ja`) | CER | 200 | 4.770% | 4.770% |

The text was identical for all 400 utterances, apart from the space that
openai-whisper puts before English text.

### Intel devices

The same 400 utterances were transcribed on the integrated GPU and the NPU of an
Intel Core Ultra 5 235 with the same settings. The fp32 baseline is
openai-whisper, and the fp16 baseline is CPU fp32. Both baselines have the same
error rates, shown below as fp32. No utterance was retried at a higher temperature.

| Language | Unit | Utterances | fp32 | Intel GPU fp32 | Intel GPU fp16 | Intel NPU fp16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English (`en`) | WER | 200 | 4.435% | 4.435% | 4.389% | 4.389% |
| Japanese (`ja`) | CER | 200 | 4.770% | 4.770% | 4.741% | 4.799% |

The NPU column was measured with models compiled by the NPU driver. The package uses
the compiler bundled in OpenVINO. With that compiler, the NPU was compared with CPU
fp32 on 250 recordings:

| Language | Source | Length | Unit | Recordings | CPU fp32 | Intel NPU fp16 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| English (`en`) | LibriSpeech dev-clean | 1.6-4.9 seconds | WER | 100 | 2.000% | 2.000% |
| English (`en`) | FLEURS | 6.1-13.1 seconds | WER | 25 | 4.699% | 4.699% |
| Japanese (`ja`) | Common Voice 17 | 2.2-4.9 seconds | CER | 100 | 12.711% | 12.638% |
| Japanese (`ja`) | FLEURS | 7.8-18.5 seconds | CER | 25 | 3.961% | 3.822% |

### int8 on CPU and Intel GPU

The same 400 utterances were transcribed with int8 and compared with CPU fp32. The CPU
run used an AMD Ryzen Threadripper PRO 7955WX, and the GPU run the integrated GPU of an
Intel Core Ultra 5 235. No utterance was retried at a higher temperature.

| Language | Unit | Utterances | CPU fp32 | CPU int8 | Intel GPU int8 |
| --- | --- | ---: | ---: | ---: | ---: |
| English (`en`) | WER | 200 | 4.435% | 4.458% | 4.435% |
| Japanese (`ja`) | CER | 200 | 4.770% | 4.751% | 4.713% |

### Languages not yet verified on CPU and Intel devices

On the CPU and Intel devices, every language of large-v3 is supported, but
accuracy is verified for English and Japanese only. All other languages are
supported and not verified.

## Versioning

Release versions come from exact `vX.Y.Z` tags and are published on PyPI.
