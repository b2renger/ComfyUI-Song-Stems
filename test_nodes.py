"""Checks the nodes on the processor, with tiny networks and no download. From this folder, with ComfyUI's Python:
    python test_nodes.py
"""
import importlib.util
import os
import sys
from dataclasses import replace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import torch  # noqa: E402

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.model_management as mm  # noqa: E402
import comfy.model_patcher  # noqa: E402

spec_ = importlib.util.spec_from_file_location("song_stems", os.path.join(HERE, "__init__.py"), submodule_search_locations=[HERE])
pack = importlib.util.module_from_spec(spec_)
sys.modules["song_stems"] = pack
spec_.loader.exec_module(pack)
nodes = sys.modules["song_stems.nodes"]

torch.set_num_threads(4)
torch.manual_seed(0)
RATE = 48000


def tiny(name, dtype):
    """The real architecture, made narrow and shallow, with random weights."""
    spec = nodes.MODELS[name]
    encoder = replace(spec.encoder, depth=2)
    config = replace(spec.separator, dim=64, heads=1, bands=16, spectral_dim=16, spectral_heads=2, feature_layers=3)
    module = nodes.StemFissionModel(nodes.AudioEncoder(encoder), [nodes.Separator(config) for _ in spec.separator_weights])
    for p in module.parameters():
        torch.nn.init.normal_(p, std=.02)
    cpu = torch.device("cpu")
    return {"name": name, "patcher": comfy.model_patcher.ModelPatcher(module.to(dtype).eval().requires_grad_(False), cpu, cpu)}


class Bar:
    """Stands in for ComfyUI's progress bar and keeps what it was told."""
    all = []

    def __init__(self, total):
        self.total, self.done, self.started = total, 0, False
        Bar.all.append(self)

    def update_absolute(self, value):
        self.done, self.started = value, True

    def update(self, value):
        assert self.started, "the bar must start at 0 before the first chunk"
        self.done += value


def count_chunks():
    """The progress bar ends full whatever the length: the networks are left out, so many lengths take a second."""
    def no_network(self, chunk):
        return torch.zeros(4, *chunk.shape)
    with mock.patch.object(nodes.StemSeparator, "_separate_chunk", no_network):
        for extend_edges in (True, False):
            for overlap in (1, 2, 4):
                for samples in (1, 44100, 352799, 352800, 352801, 529200, 529201, 705600, 1000000, 2500000):
                    s = nodes.SongSeparator(None, {nodes.STEMS: None}, nodes.STEMS, extend_edges=extend_edges, overlap=overlap)
                    s._window = lambda length, first, last: torch.ones(length)
                    with mock.patch.object(type(s), "device", torch.device("cpu")):
                        s._separate_song(torch.zeros(2, samples))
                    assert s._bar.done == s._bar.total, (extend_edges, overlap, samples, s._bar.done, s._bar.total)
    print("ok chunk count", flush=True)


def main():
    separate = nodes.SongStemsSeparate().separate
    with mock.patch("comfy.utils.ProgressBar", Bar):
        count_chunks()
        for name in nodes.SONG_MODELS:
            for dtype, songs, channels, seconds in ((torch.float32, 2, 1, 1), (torch.bfloat16, 1, 2, 9)):
                model = tiny(name, dtype)
                song = torch.randn(songs, channels, seconds * RATE) * .1
                stems = separate(model, {"waveform": song, "sample_rate": RATE}, "medium")
                assert len(stems) == 4 and all(s["sample_rate"] == RATE for s in stems)
                assert all(s["waveform"].shape == (songs, 2, seconds * RATE) for s in stems), [s["waveform"].shape for s in stems]
                assert all(s["waveform"].isfinite().all() for s in stems)
                if nodes.MODELS[name].residual:   # "other" is what the three stems leave
                    assert torch.allclose(sum(s["waveform"] for s in stems), song.expand(-1, 2, -1), atol=1e-4)
                print("ok", name, dtype, flush=True)

        # Cancel stops the run at the next chunk.
        mm.interrupt_current_processing(True)
        try:
            separate(model, {"waveform": song, "sample_rate": RATE}, "medium")
            raise AssertionError("Cancel did not stop the run")
        except mm.InterruptProcessingException:
            print("ok cancel")

    try:
        separate(model, {"waveform": torch.zeros(1, 6, RATE), "sample_rate": RATE}, "medium")
        raise AssertionError("six channels must be refused")
    except ValueError as e:
        print("ok six channels:", e)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
