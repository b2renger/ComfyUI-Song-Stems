"""ComfyUI nodes for Stem Fission (Meta): a song in, its vocals, drums, bass and everything else out."""
import os

import torch

import comfy.model_management as mm
import comfy.model_patcher
import comfy.utils
import folder_paths

from .vendor.stem_fission.encoder import AudioEncoder
from .vendor.stem_fission.models import MODELS, load_pretrained
from .vendor.stem_fission.pipeline import CHUNK_LENGTH, QUALITY, StemSeparator
from .vendor.stem_fission.separator import CHANNELS, Separator

FOLDER = "stem_fission"
folder_paths.add_model_folder_path(FOLDER, os.path.join(folder_paths.models_dir, FOLDER))

STEMS = ("vocals", "drums", "bass", "other")
SONG_MODELS = [name for name, spec in MODELS.items() if spec.stems == STEMS]

# Room for the work itself, on top of the weights, that ComfyUI frees before a run.
# Measured in bfloat16, at highest: 4.3 GB for v1-Large, 2.7 GB for v1-Small.
WORKING_MEMORY = {"v1-Large": 5 * 1024 ** 3, "v1-Small": 3 * 1024 ** 3}


class StemFissionModel(torch.nn.Module):
    """The encoder and the separators as one module, so that ComfyUI loads and unloads them together."""

    def __init__(self, encoder, separators):
        super().__init__()
        self.encoder = encoder
        self.separators = torch.nn.ModuleList(separators)


class SongSeparator(StemSeparator):
    """Meta's separator, with ComfyUI's progress bar and its Cancel button."""

    def _chunks(self, samples):
        """How many chunks _separate_song cuts a song into (test_nodes.py checks it against the real count)."""
        hop = CHUNK_LENGTH // self.overlap
        margin = CHUNK_LENGTH - hop
        if self.extend_edges:
            return len(range(0, (margin if samples > 2 * margin else 0) + samples, hop))
        return len(range(0, max(0, samples - CHUNK_LENGTH), hop)) + 1

    def _separate_song(self, mixture):
        self._bar = comfy.utils.ProgressBar(self._chunks(mixture.shape[-1]))
        self._bar.update_absolute(0)          # the model is loaded: what follows is the work
        return super()._separate_song(mixture)

    def _separate_chunk(self, chunk):
        mm.throw_exception_if_processing_interrupted()
        stems = super()._separate_chunk(chunk)
        self._bar.update(1)
        return stems


def _weights_dir(filename):
    """The folder that holds this file, or the one to download it to."""
    path = folder_paths.get_full_path(FOLDER, filename)
    return os.path.dirname(path) if path else folder_paths.get_folder_paths(FOLDER)[0]


class SongStemsLoader:
    CATEGORY = "audio/stems"
    FUNCTION = "load"
    RETURN_TYPES = ("STEM_FISSION_MODEL",)
    RETURN_NAMES = ("model",)
    DESCRIPTION = ("Loads Stem Fission (Meta, MIT). The weights are read from models/stem_fission, and downloaded there "
                   "on first use: 1.8 GB for v1-Small, 4.1 GB for v1-Large.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": (SONG_MODELS, {"default": "v1-Large", "tooltip": "v1-Large separates best. v1-Small is much faster and lighter."}),
        }}

    def load(self, model):
        spec = MODELS[model]
        device = mm.get_torch_device()
        offload = mm.unet_offload_device()
        dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32

        def weights(module, config, filename):
            return load_pretrained(module, config, filename, device=offload, dtype=dtype, weights_dir=_weights_dir(filename))

        module = StemFissionModel(
            weights(AudioEncoder, spec.encoder, spec.encoder_weights),
            [weights(Separator, spec.separator, filename) for filename in spec.separator_weights.values()])
        # A plain patcher on purpose: this network has no layers that ComfyUI can cast one by one.
        patcher = comfy.model_patcher.ModelPatcher(module, load_device=device, offload_device=offload)
        return ({"name": model, "patcher": patcher},)


class SongStemsSeparate:
    CATEGORY = "audio/stems"
    FUNCTION = "separate"
    RETURN_TYPES = ("AUDIO",) * len(STEMS)
    RETURN_NAMES = STEMS
    DESCRIPTION = ("Splits a song into vocals, drums, bass and other (everything else). The four have the length and the "
                   "sample rate of the song.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("STEM_FISSION_MODEL",),
            "audio": ("AUDIO", {"tooltip": "The song, mono or stereo, at any sample rate. The stems are stereo."}),
            "quality": (list(QUALITY), {"default": "highest", "tooltip": "With v1-Large, high takes about 3 times as long as medium and highest "
                                                                         "about 6 times. With v1-Small, high is the same as medium and highest "
                                                                         "takes twice as long."}),
        }}

    def separate(self, model, audio, quality):
        waveform = audio["waveform"]
        if waveform.shape[1] > CHANNELS:
            raise ValueError(f"The song has {waveform.shape[1]} channels: mix it down to stereo or mono first.")
        spec, patcher = MODELS[model["name"]], model["patcher"]
        # All of it or none: some weights sit beside sub-layers, where a partial load would leave them behind.
        mm.load_models_gpu([patcher], memory_required=WORKING_MEMORY[model["name"]], force_full_load=True)
        passes, overlap = QUALITY[quality]
        separator = SongSeparator(
            patcher.model.encoder, dict(zip(spec.separator_weights, patcher.model.separators)), spec.stems,
            residual=spec.residual, extend_edges=spec.extend_edges, passes=passes, overlap=overlap)
        songs = [separator.separate(song, audio["sample_rate"]) for song in waveform]
        return tuple({"waveform": torch.stack([song[stem] for song in songs]), "sample_rate": audio["sample_rate"]}
                     for stem in STEMS)


NODE_CLASS_MAPPINGS = {"SongStemsLoader": SongStemsLoader, "SongStemsSeparate": SongStemsSeparate}
NODE_DISPLAY_NAME_MAPPINGS = {"SongStemsLoader": "Load Stem Fission", "SongStemsSeparate": "Split Song into Stems (Stem Fission)"}
