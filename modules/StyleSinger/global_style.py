from pathlib import Path

import torch
from torch import nn
from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel


class GlobalStyleEncoder(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.wav2vec2 = Wav2Vec2Model(config)
        self.speaker = nn.Linear(config.hidden_size, 256)
        self.emotion = nn.Linear(config.hidden_size, 256)
        self.post_init()

    def forward(self, input_values):
        features = self.wav2vec2(input_values).last_hidden_state.mean(dim=1)
        return self.speaker(features), self.emotion(features)


class ReferenceEncoder:
    def __init__(self, path, device):
        self.device = device
        self.encoder = None
        if Path(path).is_dir():
            encoder, info = GlobalStyleEncoder.from_pretrained(
                path, local_files_only=True, output_loading_info=True)
            if info['missing_keys'] or info.get('mismatched_keys'):
                raise ValueError("Incomplete global style encoder")
            self.encoder = encoder.eval().to(device)
        else:
            from resemblyzer import VoiceEncoder
            from data_gen.tts.emotion import inference

            self.voice = VoiceEncoder(device=str(device))
            self.emotion = inference.EmotionEncoder(torch.device(device), torch.device("cpu"))
            state = torch.load(path, map_location="cpu")
            self.emotion.load_state_dict(state["model_state"])
            self.emotion.eval()

    @torch.no_grad()
    def __call__(self, path, wav):
        if self.encoder is None:
            from data_gen.tts.emotion.inference import embed_utterance, preprocess_wav

            audio = preprocess_wav(path)
            return self.voice.embed_utterance(wav), embed_utterance(audio, model=self.emotion)
        import librosa

        signal, _ = librosa.load(path, sr=16000, mono=True)
        x = torch.as_tensor(signal, device=self.device, dtype=torch.float32)
        if not x.numel() or not torch.isfinite(x).all():
            raise ValueError(f"Invalid waveform: {path}")
        x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
        speaker, emotion = self.encoder(x.unsqueeze(0))
        return speaker[0].cpu().numpy(), emotion[0].cpu().numpy()
