
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset


# ============================================================
# Dataset
# ============================================================

class KLAImageDataset(Dataset):

    def __init__(self, noisy_dir, gt_dir):

        self.noisy_dir = Path(noisy_dir)
        self.gt_dir = Path(gt_dir)

        self.filenames = sorted(
            file.name
            for file in self.noisy_dir.glob("*.npy")
        )

        if len(self.filenames) == 0:
            raise RuntimeError(
                "No .npy files found in noisy input directory."
            )

        for filename in self.filenames:

            if not (
                self.gt_dir / filename
            ).exists():

                raise FileNotFoundError(
                    f"Missing ground-truth file: {filename}"
                )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):

        filename = self.filenames[index]

        noisy = np.load(
            self.noisy_dir / filename
        ).astype(np.float32)

        gt = np.load(
            self.gt_dir / filename
        ).astype(np.float32)

        if noisy.shape != (128, 128):
            raise ValueError(
                f"{filename}: expected noisy shape "
                f"(128,128), got {noisy.shape}"
            )

        if gt.shape != (256, 256):
            raise ValueError(
                f"{filename}: expected GT shape "
                f"(256,256), got {gt.shape}"
            )

        noisy = torch.from_numpy(
            noisy
        ).unsqueeze(0)

        gt = torch.from_numpy(
            gt
        ).unsqueeze(0)

        # Exact normalization used during training.
        noisy = (
            noisy - 0.5
        ) / 0.3125

        gt = (
            gt - 0.5
        ) / 0.3125

        return noisy, gt, filename


# ============================================================
# SwinIR Window Operations
# ============================================================

def window_partition(x, window_size):

    batch, height, width, channels = x.shape

    assert height % window_size == 0
    assert width % window_size == 0

    x = x.view(
        batch,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels
    )

    x = x.permute(
        0, 1, 3, 2, 4, 5
    ).contiguous()

    windows = x.view(
        -1,
        window_size * window_size,
        channels
    )

    return windows


def window_reverse(
    windows,
    window_size,
    height,
    width,
    batch
):

    channels = windows.shape[-1]

    x = windows.view(
        batch,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        channels
    )

    x = x.permute(
        0, 1, 3, 2, 4, 5
    ).contiguous()

    x = x.view(
        batch,
        height,
        width,
        channels
    )

    return x


# ============================================================
# Window Attention
# ============================================================

class WindowAttention(nn.Module):

    def __init__(
        self,
        dim,
        window_size,
        num_heads
    ):

        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads

        head_dim = dim // num_heads

        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(
            dim,
            dim * 3,
            bias=True
        )

        self.proj = nn.Linear(
            dim,
            dim
        )

        relative_position_size = (
            2 * window_size - 1
        ) ** 2

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                relative_position_size,
                num_heads
            )
        )

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(window_size),
                torch.arange(window_size),
                indexing="ij"
            )
        )

        coords_flatten = torch.flatten(
            coords,
            1
        )

        relative_coords = (
            coords_flatten[:, :, None]
            - coords_flatten[:, None, :]
        )

        relative_coords = relative_coords.permute(
            1,
            2,
            0
        ).contiguous()

        relative_coords[:, :, 0] += (
            window_size - 1
        )

        relative_coords[:, :, 1] += (
            window_size - 1
        )

        relative_coords[:, :, 0] *= (
            2 * window_size - 1
        )

        relative_position_index = (
            relative_coords.sum(-1)
        )

        self.register_buffer(
            "relative_position_index",
            relative_position_index
        )

        nn.init.trunc_normal_(
            self.relative_position_bias_table,
            std=0.02
        )

    def forward(self, x):

        batch_windows, tokens, channels = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch_windows,
            tokens,
            3,
            self.num_heads,
            channels // self.num_heads
        )

        qkv = qkv.permute(
            2,
            0,
            3,
            1,
            4
        ).contiguous()

        query = qkv[0]
        key = qkv[1]
        value = qkv[2]

        query = query * self.scale

        attention = (
            query
            @ key.transpose(-2, -1)
        )

        relative_bias = (
            self.relative_position_bias_table[
                self.relative_position_index.view(-1)
            ]
        )

        relative_bias = relative_bias.view(
            tokens,
            tokens,
            -1
        )

        relative_bias = relative_bias.permute(
            2,
            0,
            1
        ).contiguous()

        attention = (
            attention
            + relative_bias.unsqueeze(0)
        )

        attention = torch.softmax(
            attention,
            dim=-1
        )

        output = (
            attention @ value
        )

        output = output.transpose(
            1,
            2
        ).reshape(
            batch_windows,
            tokens,
            channels
        )

        output = self.proj(output)

        return output


# ============================================================
# Transformer MLP
# ============================================================

class MLP(nn.Module):

    def __init__(
        self,
        dim,
        hidden_dim,
        dropout=0.0
    ):

        super().__init__()

        self.fc1 = nn.Linear(
            dim,
            hidden_dim
        )

        self.activation = nn.GELU()

        self.dropout1 = nn.Dropout(
            dropout
        )

        self.fc2 = nn.Linear(
            hidden_dim,
            dim
        )

        self.dropout2 = nn.Dropout(
            dropout
        )

    def forward(self, x):

        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.dropout2(x)

        return x


# ============================================================
# Shifted Swin Transformer Block
# ============================================================

class ShiftedSwinTransformerBlock(nn.Module):

    def __init__(
        self,
        dim,
        num_heads,
        window_size=8,
        shift_size=0,
        mlp_ratio=4.0,
        dropout=0.0
    ):

        super().__init__()

        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size

        assert (
            0 <= shift_size < window_size
        )

        self.norm1 = nn.LayerNorm(
            dim
        )

        self.attention = WindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads
        )

        self.norm2 = nn.LayerNorm(
            dim
        )

        hidden_dim = int(
            dim * mlp_ratio
        )

        self.mlp = MLP(
            dim=dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

    def forward(self, x):

        shortcut = x

        batch, height, width, channels = x.shape

        x = self.norm1(x)

        if self.shift_size > 0:

            shifted_x = torch.roll(
                x,
                shifts=(
                    -self.shift_size,
                    -self.shift_size
                ),
                dims=(1, 2)
            )

        else:

            shifted_x = x

        windows = window_partition(
            shifted_x,
            self.window_size
        )

        windows = self.attention(
            windows
        )

        shifted_x = window_reverse(
            windows,
            self.window_size,
            height,
            width,
            batch
        )

        if self.shift_size > 0:

            x = torch.roll(
                shifted_x,
                shifts=(
                    self.shift_size,
                    self.shift_size
                ),
                dims=(1, 2)
            )

        else:

            x = shifted_x

        x = shortcut + x

        shortcut = x

        x = self.norm2(x)

        x = self.mlp(x)

        x = shortcut + x

        return x


# ============================================================
# SwinIR Backbone
# ============================================================

class SwinIRBackbone(nn.Module):

    def __init__(
        self,
        dim=48,
        num_heads=4,
        window_size=8,
        depth=4,
        mlp_ratio=4.0
    ):

        super().__init__()

        blocks = []

        for block_index in range(depth):

            shift_size = (
                0
                if block_index % 2 == 0
                else window_size // 2
            )

            blocks.append(
                ShiftedSwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift_size,
                    mlp_ratio=mlp_ratio
                )
            )

        self.blocks = nn.Sequential(
            *blocks
        )

        self.norm = nn.LayerNorm(
            dim
        )

    def forward(self, x):

        residual = x

        x = self.blocks(x)

        x = self.norm(x)

        x = x + residual

        return x


# ============================================================
# Reconstruction Module
# ============================================================

class ReconstructionModule(nn.Module):

    def __init__(
        self,
        dim=48,
        output_channels=1
    ):

        super().__init__()

        self.expand = nn.Conv2d(
            dim,
            dim * 4,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.pixel_shuffle = nn.PixelShuffle(
            upscale_factor=2
        )

        self.output = nn.Conv2d(
            dim,
            output_channels,
            kernel_size=3,
            stride=1,
            padding=1
        )

    def forward(self, x):

        x = self.expand(x)

        x = self.pixel_shuffle(x)

        x = self.output(x)

        return x


# ============================================================
# KLA SwinIR Model
# ============================================================

class KLASwinIR(nn.Module):

    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        dim=48,
        num_heads=4,
        window_size=8,
        depth=4
    ):

        super().__init__()

        self.shallow_conv = nn.Conv2d(
            in_channels,
            dim,
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.backbone = SwinIRBackbone(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            depth=depth
        )

        self.reconstruction = ReconstructionModule(
            dim=dim,
            output_channels=out_channels
        )

    def forward(self, x):

        x = self.shallow_conv(x)

        x = x.permute(
            0,
            2,
            3,
            1
        ).contiguous()

        x = self.backbone(x)

        x = x.permute(
            0,
            3,
            1,
            2
        ).contiguous()

        x = self.reconstruction(x)

        return x


# ============================================================
# Charbonnier Loss
# ============================================================

class CharbonnierLoss(nn.Module):

    def __init__(self, epsilon=1e-3):

        super().__init__()

        self.epsilon = epsilon

    def forward(
        self,
        prediction,
        target
    ):

        difference = (
            prediction - target
        )

        loss = torch.sqrt(
            difference ** 2
            + self.epsilon ** 2
        )

        return loss.mean()


# ============================================================
# Training
# ============================================================

def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for inputs, targets, _ in loader:

            inputs = inputs.to(
                device,
                non_blocking=True
            )

            targets = targets.to(
                device,
                non_blocking=True
            )

            outputs = model(
                inputs
            )

            loss = criterion(
                outputs,
                targets
            )

            total_loss += (
                loss.item()
            )

            batches += 1

    model.train()

    return (
        total_loss / batches
    )


def main():

    parser = argparse.ArgumentParser(
        description="KLA Image Restoration Training"
    )

    parser.add_argument(
        "--noisy_dir",
        required=True
    )

    parser.add_argument(
        "--gt_dir",
        required=True
    )

    parser.add_argument(
        "--output_dir",
        default="./checkpoints"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    torch.manual_seed(
        args.seed
    )

    np.random.seed(
        args.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = KLAImageDataset(
        args.noisy_dir,
        args.gt_dir
    )

    # Exact 90/10 split used in the project.
    rng = np.random.default_rng(
        args.seed
    )

    indices = np.arange(
        len(dataset)
    )

    rng.shuffle(indices)

    train_size = int(
        len(dataset) * 0.90
    )

    train_indices = (
        indices[:train_size]
    )

    val_indices = (
        indices[train_size:]
    )

    train_subset = Subset(
        dataset,
        train_indices.tolist()
    )

    val_subset = Subset(
        dataset,
        val_indices.tolist()
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    model = KLASwinIR().to(
        device
    )

    criterion = CharbonnierLoss(
        epsilon=1e-3
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )

    best_val_loss = float("inf")

    print("========== KLA TRAINING ==========")
    print("Device:", device)
    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )
    print(
        "Training samples:",
        len(train_subset)
    )
    print(
        "Validation samples:",
        len(val_subset)
    )
    print(
        "Batch size:",
        args.batch_size
    )
    print(
        "Learning rate:",
        args.learning_rate
    )
    print(
        "Weight decay:",
        args.weight_decay
    )
    print(
        "Epochs:",
        args.epochs
    )

    for epoch in range(
        1,
        args.epochs + 1
    ):

        model.train()

        running_loss = 0.0

        for inputs, targets, _ in train_loader:

            inputs = inputs.to(
                device,
                non_blocking=True
            )

            targets = targets.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            outputs = model(
                inputs
            )

            loss = criterion(
                outputs,
                targets
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item()
            )

        train_loss = (
            running_loss
            / len(train_loader)
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step()

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        is_best = (
            val_loss < best_val_loss
        )

        if is_best:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "optimizer_state_dict":
                        optimizer.state_dict(),
                    "scheduler_state_dict":
                        scheduler.state_dict(),
                    "train_loss":
                        train_loss,
                    "val_loss":
                        val_loss
                },
                output_dir
                / "best_model.pth"
            )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "scheduler_state_dict":
                    scheduler.state_dict(),
                "train_loss":
                    train_loss,
                "val_loss":
                    val_loss
            },
            output_dir
            / "latest_checkpoint.pth"
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_loss:.6f} | "
            f"LR: {current_lr:.8f} | "
            f"Best: {is_best}"
        )

    print("\n========== TRAINING COMPLETE ==========")
    print(
        "Best validation loss:",
        best_val_loss
    )
    print(
        "Best checkpoint:",
        output_dir / "best_model.pth"
    )


if __name__ == "__main__":
    main()
