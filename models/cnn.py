from torch import nn

from models.base import ArchetypeModel


class CNN(ArchetypeModel):
    def __init__(
        self,
        learning_rate: float,
        weight_decay: float,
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

        # To scale parameters up/down, channels can be reduced
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32, num_classes))

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x
