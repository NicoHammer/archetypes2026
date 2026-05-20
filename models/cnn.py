from torch import nn

from models.base import ArchetypeModel


class CNN(ArchetypeModel):
    def __init__(
        self,
        learning_rate: float,
        weight_decay: float,
        hidden_dims: tuple[int, ...],
        dropout: float = 0.25,
        in_channels: int = 1,
        num_classes: int = 1,
        # TODO add regression stuff
        task_type: str = "classification",
    ):
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay)
        self.save_hyperparameters()

        # Use approach from https://www.deeplearningbook.org/contents/convnets.html
        # Just simple 3x3 receptive field, then put information into channels
        # Following the rule: increase channels per layer to capture more complex patterns, following the doubling rule from Geron ("double the number of feature maps per layer")
        self.features = nn.Sequential()
        in_ch = in_channels
        for out_ch in hidden_dims:
            self.features.append(self._make_conv_block(in_ch, out_ch))
            in_ch = out_ch

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(hidden_dims[-1], num_classes)
        )

    def _make_conv_block(self, in_ch, out_ch, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x
