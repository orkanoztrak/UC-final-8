import argparse
import os

import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

import numpy as np

from model import DeepLGR
from data import TaxiBJDataset, load_taxibj, load_external_data, EXTERNAL_DIM


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="DeepLGR with external features on TaxiBJ")
parser.add_argument("--external", choices=["on", "off", "both"], default="both",
                    help="'on' = with core modulation, 'off' = original DeepLGR, 'both' = run the ablation")
parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                    help="one run per seed and setting, e.g. --seeds 42 43 44")
parser.add_argument("--years", nargs="+", default=["15"], choices=["13", "14", "15", "16"],
                    help="which yearly TaxiBJ flow files to use, e.g. --years 13 14 15")
parser.add_argument("--data-dir", default="data/TaxiBJ")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--lr", type=float, default=0.005)
parser.add_argument("--batch-size", type=int, default=16)
args = parser.parse_args()

# Set the device according to what is available
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
data, dates = load_taxibj([
    os.path.join(args.data_dir, f"BJ{year}_M32x32_T30_InOut.h5")
    for year in args.years
])

weather, holidays = load_external_data(
    os.path.join(args.data_dir, "BJ_Meteorology.h5"),
    os.path.join(args.data_dir, "BJ_Holiday.txt")
)

# Configure sample size for closeness, period and trend
t_params = (5, 3, 3)

# Construct dataset
dataset = TaxiBJDataset(
    data,
    dates,
    weather,
    holidays,
    t_params=t_params
)

# Chronological split: first 80% train, next 10% validation, last 10% test
train_ratio = 0.8
validation_ratio = 0.9

dataset_size = len(dataset)
train_size = int(train_ratio * dataset_size)
validation_size = int(validation_ratio * dataset_size)

train_indices = range(0, train_size)
val_indices = range(train_size, validation_size)
test_indices = range(validation_size, dataset_size)

# Scaling statistics come from the training period only
dataset.fit_normalization(train_indices)

train_dataset = Subset(dataset, train_indices)
val_dataset = Subset(dataset, val_indices)
test_dataset = Subset(dataset, test_indices)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Test samples:", len(test_dataset))
print(f"Flow range used for scaling: [{dataset.flow_min:.1f}, {dataset.flow_max:.1f}]")
print("External feature size:", EXTERNAL_DIM)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def train_loop(
    model,
    train_loader,
    val_loader,
    device,
    checkpoint_path,
    epochs=100,
    learning_rate=0.005,
):

    # Keep track of the best epoch
    best_epoch = 0

    # L1Loss is equivalent to MAE used in the paper (computed on scaled flows)
    criterion = nn.L1Loss()

    # Use the Adam optimizer with the learning rate like in the paper
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_mae = float("inf")

    history = {
        "train_loss": [],
        "val_mae": [],
        "val_smape": []
    }

    for epoch in range(epochs):
        # Set model to training mode
        model.train()

        # Keep track of loss
        total_loss = 0.0
        total_samples = 0

        # Since the model uses three input tensors as input and concatenates them itself,
        # we need to retrieve them separately and store them all on the used device.
        # We also need to store the targets.
        for closeness, period, trend, external, target in train_loader:
            closeness = closeness.to(device)
            period = period.to(device)
            trend = trend.to(device)
            external = external.to(device)
            target = target.to(device)

            # Reset gradients
            optimizer.zero_grad()

            # Forward pass
            predictions = model((
                closeness,
                period,
                trend),
                external
            )

            # Calculate loss
            loss = criterion(predictions, target)

            # Backpropagation
            loss.backward()

            # Update parameters
            optimizer.step()

            # Keep track of total loss
            total_loss += loss.item() * target.size(0)
            total_samples += target.size(0)

        # Training MAE on the scaled [-1, 1] flows
        train_loss = total_loss / total_samples

        # Calculate performance on validation set (in original flow units)
        val_mae, val_smape = evaluate(
            model,
            val_loader,
            device
        )

        # Store loss
        history["train_loss"].append(train_loss)
        history["val_mae"].append(val_mae)
        history["val_smape"].append(val_smape)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train MAE (scaled): {train_loss:.4f} "
            f"Val MAE: {val_mae:.4f} "
            f"Val SMAPE: {val_smape:.4f}"
        )

        # Save best model (one file per run, overwritten when the model improves)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

    return model, history, best_epoch


def evaluate(model, dataloader, device):
    # Set mode to test mode
    model.eval()

    # Keep track of both total absolute error (for MAE) and smape metric
    total_absolute_error = 0.0
    total_smape = 0.0
    total_elements = 0

    with torch.no_grad():
        for closeness, period, trend, external, target in dataloader:
            # Store each input tensor and the labels on the correct device
            closeness = closeness.to(device)
            period = period.to(device)
            trend = trend.to(device)
            external = external.to(device)
            target = target.to(device)

            # Obtain predictions
            predictions = model((
                closeness,
                period,
                trend),
                external
            )

            # Report errors in original flow counts, not in the scaled range
            predictions = dataset.inverse_scale_flow(predictions)
            target = dataset.inverse_scale_flow(target)

            # Store total absolute error
            total_absolute_error += torch.abs(
                predictions - target
            ).sum().item()

            # SMAPE as |p - y| / (|p| + |y|), which lies in [0, 1].
            # (The other common definition multiplies by 2 and lies in [0, 2].)
            denominator = (
                torch.abs(target) +
                torch.abs(predictions)
            ).clamp_min(1e-8)

            total_smape += (
                torch.abs(predictions - target) /
                denominator
            ).sum().item()

            total_elements += target.numel()

    # Calculate evaluation metrics
    mae = total_absolute_error / total_elements
    smape = total_smape / total_elements

    return mae, smape


def run(use_external, seed):
    tag = "external" if use_external else "baseline"
    print(f"\n===== {tag}, seed {seed} =====")

    # Set seed for reproducibility (also fixes the shuffling order)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    # drop_last avoids a batch of size 1, which BatchNorm on the
    # 1x1 pooled GlobalNet branch cannot handle in training mode
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Initiate the model
    model = DeepLGR(
        in_channels=2,
        out_channels=2,
        n_residuals=9,
        n_filters=64,
        t_params=t_params,
        height=32,
        width=32,
        pred_step=1,
        flag_global=True,
        predictor="td",
        external_dim=EXTERNAL_DIM,
        use_external=use_external
    ).to(device)

    checkpoint_path = f"best_model_{tag}_seed{seed}.pth"

    # Train the model
    model, history, best_epoch = train_loop(
        model,
        train_loader,
        val_loader,
        device,
        checkpoint_path,
        epochs=args.epochs,
        learning_rate=args.lr
    )

    # Evaluate the best model
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    test_mae, test_smape = evaluate(model, test_loader, device)

    print(f"[{tag}, seed {seed}] best epoch {best_epoch + 1} | "
          f"Test MAE: {test_mae:.4f} | Test SMAPE: {test_smape:.4f}")
    return test_mae, test_smape


# ---------------------------------------------------------------------------
# Experiments: same data, split and seeds for both settings
# ---------------------------------------------------------------------------
settings = {"on": [True], "off": [False], "both": [False, True]}[args.external]

results = {}
for use_external in settings:
    results[use_external] = [run(use_external, seed) for seed in args.seeds]

print("\n===== Summary (test set, original flow units) =====")
for use_external, runs in results.items():
    maes = np.array([r[0] for r in runs])
    smapes = np.array([r[1] for r in runs])
    name = "DeepLGR + external" if use_external else "DeepLGR baseline"
    print(f"{name:20s} MAE {maes.mean():.4f} ± {maes.std():.4f} | "
          f"SMAPE {smapes.mean():.4f} ± {smapes.std():.4f} | {len(runs)} seed(s)")
