
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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

        attention = F.softmax(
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
# MLP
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

        self.norm1 = nn.LayerNorm(dim)

        self.attention = WindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads
        )

        self.norm2 = nn.LayerNorm(dim)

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

        self.dim = dim
        self.depth = depth

        blocks = []

        for block_index in range(depth):

            shift_size = (
                0
                if block_index % 2 == 0
                else window_size // 2
            )

            block = ShiftedSwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=shift_size,
                mlp_ratio=mlp_ratio
            )

            blocks.append(block)

        self.blocks = nn.Sequential(
            *blocks
        )

        self.norm = nn.LayerNorm(dim)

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
# KLA SwinIR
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
# Evaluation
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="KLA Image Restoration Evaluator"
    )

    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing input .npy images"
    )

    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory where restored .npy images will be written"
    )

    parser.add_argument(
        "--weights",
        default="./model/best_model.pth",
        help="Path to trained model checkpoint"
    )

    args = parser.parse_args()

    input_dir = Path(
        args.input_dir
    )

    output_dir = Path(
        args.output_dir
    )

    weights = Path(
        args.weights
    )

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    if not weights.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = KLASwinIR().to(device)

    checkpoint = torch.load(
        weights,
        map_location=device,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint[
                "state_dict"
            ]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    input_files = sorted(
        input_dir.glob("*.npy")
    )

    if len(input_files) == 0:
        raise RuntimeError(
            "No .npy files found in input directory."
        )

    print("========== KLA EVALUATION ==========")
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
        "Input images:",
        len(input_files)
    )

    import time

    start_time = time.perf_counter()

    with torch.no_grad():

        for index, input_file in enumerate(
            input_files,
            start=1
        ):

            noisy = np.load(
                input_file
            ).astype(
                np.float32
            )

            if noisy.shape != (128, 128):
                raise ValueError(
                    f"{input_file.name}: "
                    f"expected (128,128), "
                    f"got {noisy.shape}"
                )

            tensor = torch.from_numpy(
                noisy
            ).unsqueeze(
                0
            ).unsqueeze(
                0
            )

            tensor = (
                tensor - 0.5
            ) / 0.3125

            tensor = tensor.to(
                device
            )

            prediction = model(
                tensor
            )

            restored = (
                prediction * 0.3125
                + 0.5
            )

            restored = torch.clamp(
                restored,
                0.0,
                1.0
            )

            restored = (
                restored.squeeze()
                .cpu()
                .numpy()
                .astype(
                    np.float32
                )
            )

            if restored.shape != (256, 256):
                raise RuntimeError(
                    f"{input_file.name}: "
                    f"unexpected output shape "
                    f"{restored.shape}"
                )

            if not np.isfinite(
                restored
            ).all():
                raise RuntimeError(
                    f"{input_file.name}: "
                    "non-finite output"
                )

            output_file = (
                output_dir
                / input_file.name
            )

            np.save(
                output_file,
                restored
            )

            if (
                index % 50 == 0
                or index == len(input_files)
            ):
                print(
                    f"Processed "
                    f"{index}/{len(input_files)}"
                )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    output_files = sorted(
        output_dir.glob("*.npy")
    )

    print("\n========== EVALUATION COMPLETE ==========")
    print(
        "Images processed:",
        len(input_files)
    )
    print(
        "Output resolution:",
        "256 × 256"
    )
    print(
        "Output dtype:",
        "float32"
    )
    print(
        "Total time:",
        f"{elapsed:.3f} seconds"
    )
    print(
        "Average time/image:",
        f"{elapsed / len(input_files) * 1000:.3f} ms"
    )

    if {
        f.name for f in input_files
    } != {
        f.name for f in output_files
    }:
        raise RuntimeError(
            "Filename correspondence failed."
        )

    print(
        "Filename correspondence: PASS"
    )

    print(
        "Output validation: PASS"
    )


if __name__ == "__main__":
    main()
