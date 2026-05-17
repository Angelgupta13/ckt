import torch
from dataclasses import dataclass


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Config:
    device: torch.device = None
    tabular_path: str = "data/text datset/kidney_disease.csv"
    image_root: str = "data/image datset/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"

    val_size: float = 0.10
    test_size: float = 0.20

    k_neighbors: int = 5

    gcn_hidden: int = 64
    gcn_epochs: int = 300
    gcn_lr: float = 0.005
    gcn_wd: float = 5e-4
    gcn_dropout: float = 0.5
    gcn_folds: int = 5

    img_size: tuple = (128, 128)
    cnn_epochs: int = 40
    cnn_lr: float = 1e-3
    cnn_wd: float = 1e-3
    cnn_batch: int = 64
    cnn_lr_step: int = 12
    cnn_lr_gamma: float = 0.5
    cnn_dropout: float = 0.3
    cnn_early_stop_patience: int = 8
    cnn_freeze_epochs: int = 0
    cnn_pretrained: bool = False
    max_images_per_class: int = 2000

    fusion_epochs: int = 150
    fusion_lr: float = 1e-3

    cf_lr: float = 0.05
    cf_steps: int = 300
    cf_lambda_l2: float = 0.5
    cf_lambda_l1: float = 0.3
    cf_target_prob: float = 0.90
    frozen_features: tuple = ("age",)

    seed: int = 42


CFG = Config(device=get_device())
print(f"Using device: {CFG.device}")
