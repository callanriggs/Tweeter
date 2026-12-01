"""PANNs Cnn10 backbone (AudioSet-pretrained) adapted for 17-class SF bird call transfer learning.

Architecture matches qiuqiangkong/audioset_tagging_cnn's Cnn10 exactly so the pretrained
checkpoint's state_dict loads without renaming. The model consumes raw waveform input —
its frozen torchlibrosa frontend (Spectrogram -> LogmelFilterBank) performs the log-mel
conversion internally with the exact STFT params the checkpoint was trained with, and
self.spec_augmenter applies SpecAugment-style time/frequency masking automatically
whenever the model is in .train() mode.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import Spectrogram, LogmelFilterBank
from torchlibrosa.augmentation import SpecAugmentation

from src.config import SAMPLE_RATE, WINDOW_SIZE, HOP_SIZE, MEL_BINS, FMIN, FMAX, CNN10_CHECKPOINT

AUDIOSET_CLASSES = 527


def init_layer(layer):
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, "bias") and layer.bias is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn):
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.init_weight()

    def init_weight(self):
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(self, x, pool_size=(2, 2), pool_type="avg"):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "max":
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg":
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg+max":
            x = F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(x, kernel_size=pool_size)
        else:
            raise ValueError(pool_type)
        return x


class Cnn10(nn.Module):
    """Exact architecture of the pretrained AudioSet Cnn10 (527-class head)."""

    def __init__(self, sample_rate, window_size, hop_size, mel_bins, fmin, fmax, classes_num):
        super().__init__()

        self.spectrogram_extractor = Spectrogram(
            n_fft=window_size, hop_length=hop_size, win_length=window_size,
            window="hann", center=True, pad_mode="reflect", freeze_parameters=True,
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax,
            ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True,
        )
        self.spec_augmenter = SpecAugmentation(time_drop_width=64, time_stripes_num=2, freq_drop_width=8, freq_stripes_num=2)

        self.bn0 = nn.BatchNorm2d(mel_bins)

        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)

        self.fc1 = nn.Linear(512, 512, bias=True)
        self.fc_audioset = nn.Linear(512, classes_num, bias=True)

        self.init_weight()

    def init_weight(self):
        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def forward(self, input):
        """input: (batch_size, data_length) raw waveform."""
        x = self.spectrogram_extractor(input)
        x = self.logmel_extractor(x)

        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        if self.training:
            x = self.spec_augmenter(x)

        x = self.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = torch.mean(x, dim=3)

        (x1, _) = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        embedding = F.dropout(x, p=0.5, training=self.training)
        clipwise_output = torch.sigmoid(self.fc_audioset(x))

        return {"clipwise_output": clipwise_output, "embedding": embedding}


class BirdCnn10(nn.Module):
    """Cnn10 backbone with the 527-class AudioSet head swapped for our 17-class head.

    Freeze policy (tuned for ~50-100 samples/class): conv_block1-3 stay frozen (generic
    low-level time-frequency features transfer regardless of domain). conv_block4, fc1,
    and the new classification head are trainable — enough capacity to specialize toward
    bird-call patterns without enough free parameters to overfit ~1500 training recordings.
    """

    def __init__(self, num_classes, freeze_until_block=4):
        super().__init__()
        self.backbone = Cnn10(SAMPLE_RATE, WINDOW_SIZE, HOP_SIZE, MEL_BINS, FMIN, FMAX, AUDIOSET_CLASSES)
        self.backbone.fc_audioset = nn.Identity()  # drop the 527-class AudioSet head
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(512, num_classes)
        init_layer(self.classifier)

        self.freeze_until_block = freeze_until_block
        self._apply_freeze_policy()

    def load_pretrained(self, checkpoint_path=CNN10_CHECKPOINT, map_location="cpu"):
        ckpt = torch.load(checkpoint_path, map_location=map_location)
        state_dict = ckpt["model"] if "model" in ckpt else ckpt
        # fc_audioset was replaced with Identity (no params) so its pretrained weights are
        # simply absent from this model's state_dict and get skipped via strict=False.
        missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
        real_missing = [m for m in missing if not m.startswith("fc_audioset")]
        if real_missing:
            raise RuntimeError(f"Unexpected missing keys when loading Cnn10 checkpoint: {real_missing}")
        return missing, unexpected

    def _apply_freeze_policy(self):
        blocks = [self.backbone.conv_block1, self.backbone.conv_block2, self.backbone.conv_block3]
        n_frozen_blocks = min(self.freeze_until_block, len(blocks))
        frozen_modules = [self.backbone.bn0] + blocks[:n_frozen_blocks]
        for m in frozen_modules:
            for p in m.parameters():
                p.requires_grad = False
        # spectrogram/logmel extractors are already frozen internally (freeze_parameters=True)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, waveform):
        out = self.backbone(waveform)
        embedding = out["embedding"]
        logits = self.classifier(self.dropout(embedding))
        return logits


def build_model(num_classes, pretrained=True):
    model = BirdCnn10(num_classes)
    if pretrained:
        model.load_pretrained()
    return model


if __name__ == "__main__":
    from src.config import NUM_CLASSES, CHUNK_SAMPLES

    m = build_model(NUM_CLASSES)
    n_total = sum(p.numel() for p in m.parameters())
    n_trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"Total params: {n_total:,}  Trainable: {n_trainable:,} ({100*n_trainable/n_total:.1f}%)")

    dummy = torch.randn(2, CHUNK_SAMPLES)
    m.eval()
    with torch.no_grad():
        logits = m(dummy)
    print("Output shape:", logits.shape)
    assert logits.shape == (2, NUM_CLASSES)
    print("Smoke test passed.")
