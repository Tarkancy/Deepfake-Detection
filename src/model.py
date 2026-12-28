
import torch
import torch.nn as nn
from torchvision import models


class DeepfakeCNNLSTM(nn.Module):
    def __init__(
        self,
        hidden_size=256,
        num_layers=2,
        num_classes=2,
        dropout=0.3,
        unfreeze_last_blocks=2,
        pooling="last"
    ):
        super(DeepfakeCNNLSTM, self).__init__()
        self.pooling = pooling

        # EfficientNet-B0
        weights = models.EfficientNet_B0_Weights.DEFAULT
        self.cnn = models.efficientnet_b0(weights=weights)
        self.cnn.classifier = nn.Identity()

        # Önce bütün CNN katmanlarını dondur
        for parameter in self.cnn.parameters():
            parameter.requires_grad = False

        # EfficientNet'in son bloklarını eğitime aç
        total_blocks = len(self.cnn.features)
        unfreeze_last_blocks = max(
            0, min(unfreeze_last_blocks, total_blocks)
        )

        if unfreeze_last_blocks > 0:
            for block in self.cnn.features[
                total_blocks - unfreeze_last_blocks:
            ]:
                for parameter in block.parameters():
                    parameter.requires_grad = True

        self.unfreeze_last_blocks = unfreeze_last_blocks

        # LSTM
        cnn_features = 1280

        self.lstm = nn.LSTM(
            input_size=cnn_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        batch_size, num_frames, channels, height, width = x.shape

        x = x.reshape(
            batch_size * num_frames,
            channels,
            height,
            width
        )

        # CNN: kısmen eğitime açık
        features = self.cnn(x)

        features = features.reshape(
            batch_size,
            num_frames,
            -1
        )

        lstm_output, (hidden, cell) = self.lstm(features)

        if self.pooling == "mean":
            pooled_output = lstm_output.mean(dim=1)
        else:
            pooled_output = lstm_output[:, -1, :]

        output = self.dropout(pooled_output)
        output = self.fc(output)

        return output

    def train(self, mode=True):
        super().train(mode)

        # Eğitime kapalı CNN katmanlarının BatchNorm
        # istatistiklerini sabit tut
        for block in self.cnn.features[
            :len(self.cnn.features) - self.unfreeze_last_blocks
        ]:
            block.eval()

        return self
