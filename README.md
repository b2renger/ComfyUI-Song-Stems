# ComfyUI-Song-Stems

Split a song into **vocals**, **drums**, **bass** and **other** (everything else) in ComfyUI, with
[Stem Fission](https://github.com/facebookresearch/stem-fission) by Meta. Code and weights are MIT.

![Load Audio, Load Stem Fission and Split Song into Stems, with one Save Audio for each of the four stems](example_workflows/split_a_song.png)

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/b2renger/ComfyUI-Song-Stems
```

Restart ComfyUI. There is nothing to install with pip: the five files of Stem Fission that the nodes
use are in `vendor/`, and PyTorch and torchaudio come with ComfyUI. Tested with PyTorch 2.8 on Windows.

The weights go in `ComfyUI/models/stem_fission/` (or a `stem_fission` folder of your
`extra_model_paths.yaml`). They are downloaded there, and checked, the first time a model is used.
To fetch them yourself, take these files from
[facebook/stem-fission](https://huggingface.co/facebook/stem-fission/tree/main):

| Model | Files | Size |
|---|---|---|
| v1-Large | `stem-fission-v1-Large-encoder-8045edcd.pt`, `stem-fission-v1-Large-vocals-9b7b98a7.pt`, `stem-fission-v1-Large-drums-d6cba0a7.pt`, `stem-fission-v1-Large-bass-ebeedc44.pt` | 4.1 GB |
| v1-Small | `stem-fission-v1-Small-encoder-da2aaa09.pt`, `stem-fission-v1-Small-separator-967e9642.pt` | 1.8 GB |

## Nodes

Both are under `audio/stems`. A ready graph is in `example_workflows/split_a_song.json`
(in ComfyUI: Templates, then this pack's name).

**Load Stem Fission**: `v1-Large` separates best, `v1-Small` is much faster and lighter. ComfyUI manages the
model like its own: it is unloaded when another model needs the room.

**Split Song into Stems (Stem Fission)**: takes a song, mono or stereo, of any length and sample rate, and gives four
stereo sounds of the same length and sample rate.

| Quality | v1-Large | v1-Small |
|---|---|---|
| medium | 1 pass, each moment heard twice | each moment heard twice |
| high | 3 passes, each moment heard twice | the same as medium |
| highest | 3 passes, each moment heard 4 times | each moment heard 4 times |

Measured on an RTX PRO 6000 with PyTorch 2.8, for a 39-second song and with the model already loaded:

| | medium | high | highest | Memory PyTorch takes, at most |
|---|---|---|---|---|
| v1-Large | 15 s | 44 s | 88 s | 6.4 GB |
| v1-Small | 1.5 s | the same as medium | 3 s | 3.6 GB |

Loading adds 1 to 6 seconds. The time grows with the length of the song, the memory does not: five minutes took 20 seconds
and 3.6 GB with v1-Small at highest.

The two models do not always agree on where soft, high hits belong (*drums* or *other*): try the other one when a stem is
not what you expected.

With v1-Large, *other* is the song minus the three other stems, so the four add up to the song exactly.
A part the song does not have comes back almost silent.

## Test

```bash
python test_nodes.py
```

with ComfyUI's Python, from this folder: tiny networks on the processor, no download, about 20 seconds.

## Where the code comes from

- `vendor/stem_fission/`: `encoder.py`, `models.py`, `pipeline.py`, `rotary.py` and `separator.py` of
  [facebookresearch/stem-fission](https://github.com/facebookresearch/stem-fission) at
  `68b464ecb92f6d6b60747e52a46279b77e401db5`, unchanged but for their `import` lines. MIT, Meta Platforms, and MIT,
  PupuM2D contributors: both licences are beside them.
- The rest: MIT, b2renger.

[Verolelb/ComfyUI-Stem-Fission](https://github.com/Verolelb/ComfyUI-Stem-Fission) is another node for the same model,
which uses Meta's package installed with pip. The two can be installed together.

This is an independent project, not made or endorsed by Meta. Only split music that you have the right to use.
