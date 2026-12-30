import argparse
import inspect
import os
from functools import lru_cache

import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

from model import DeepLGR
from data import TaxiBJDataset, load_taxibj, load_external_data, EXTERNAL_DIM


# Set the device according to what is available
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Default configuration = the baseline (DeepLGR + external features).
# Every key can be overridden with train_deeplgr(key=value).
# Any argument of DeepLGR.__init__ (e.g. n_filters, n_residuals, flag_global)
# can be passed too, even if it is not listed here.
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    # Data
    years=("15",),              # yearly TaxiBJ flow files, e.g. ("13", "14", "15")
    data_dir="data/TaxiBJ",
    t_params=(5, 3, 3),         # closeness, period, trend (used by data and model)

    # Training
    epochs=100,
    lr=0.001,
    batch_size=16,
    seed=42,

    # Model
    use_external=True,          # False = original DeepLGR without external features
    modulator_hidden=32,       # hidden size of the core modulator
    core_modulation="full",     # "full" or "feature"
    n_residuals=9,
    n_filters=64,
)

# Keys handled by the data pipeline and the training loop; everything else goes to DeepLGR
DATA_KEYS = {"years", "data_dir", "t_params"}
TRAIN_KEYS = {"epochs", "lr", "batch_size", "seed", "run_name", "checkpoint_dir", "verbose"}
MODEL_KEYS = set(inspect.signature(DeepLGR.__init__).parameters) - {"self"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def prepare_data(years, data_dir, t_params):
    # Cached: runs with the same data settings (e.g. all runs of an ablation) load the files only once
    data, dates = load_taxibj([
        os.path.join(data_dir, f"BJ{year}_M32x32_T30_InOut.h5")
        for year in years
    ])

    weather, holidays = load_external_data(
        os.path.join(data_dir, "BJ_Meteorology.h5"),
        os.path.join(data_dir, "BJ_Holiday.txt")
    )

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

    print(f"Data years {', '.join(years)}: "
          f"{len(train_indices)} train / {len(val_indices)} val / {len(test_indices)} test samples, "
          f"flow range [{dataset.flow_min:.1f}, {dataset.flow_max:.1f}], external size {EXTERNAL_DIM}")

    return (
        dataset,
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
        Subset(dataset, test_indices),
    )


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------
def train_loop(
    model,
    train_loader,
    val_loader,
    dataset,
    device,
    checkpoint_path,
    epochs=100,
    learning_rate=0.005,
    verbose=True,
):

    # Keep track of the best epoch
    best_epoch = 0

    # L1Loss is equivalent to MAE used in the paper (computed on scaled flows)
    criterion = nn.L1Loss()

    # Use the Adam optimizer with the learning rate like in the paper
    # Explicitly filter for parameters that are unfrozen, since we perform both full training and finetuning
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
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
        # Naturally we also need to store the targets.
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

        # Training MAE in original flow units (min-max scaling is linear, so MAE converts exactly)
        train_loss = total_loss / total_samples * (dataset.flow_max - dataset.flow_min)

        # Calculate performance on validation set (in original flow units)
        val_mae, val_smape = evaluate(
            model,
            val_loader,
            dataset,
            device
        )

        # Store loss
        history["train_loss"].append(train_loss)
        history["val_mae"].append(val_mae)
        history["val_smape"].append(val_smape)

        if verbose:
            print(
                f"Epoch [{epoch+1}/{epochs}] "
                f"Train MAE: {train_loss:.4f} "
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


def evaluate(model, dataloader, dataset, device):
    # Set mode to test mode
    model.eval()

    # Keep track of both total absolute error (for MAE) and smape metric
    total_absolute_error = 0.0
    total_smape = 0.0
    total_elements = 0

    with torch.no_grad():
        for closeness, period, trend, external, target in dataloader:
            # Again, store each input tensor and the labels on the correct device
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


def freeze_parameters(model):
    """Helper function to freeze all parameters except the external core_modulator."""
    for name, param in model.named_parameters():
        param.requires_grad = (
            name.startswith("core_modulator.")
        )


def train_deeplgr(run_name="baseline",
                  checkpoint_dir="checkpoints",
                  verbose=True,
                  pretrain_finetune=False,
                  core_modulation="full",
                  **overrides):
    # Train and test one DeepLGR model. Everything not given falls back to DEFAULTS.
    # Returns a dict with the per-epoch history and the test scores of the best epoch.
    unknown = set(overrides) - DATA_KEYS - TRAIN_KEYS - MODEL_KEYS
    if unknown:
        raise TypeError(f"Unknown setting(s) {sorted(unknown)}. "
                        f"Valid: {sorted(DATA_KEYS | TRAIN_KEYS | MODEL_KEYS)}")

    cfg = {**DEFAULTS, **overrides}
    seed = cfg["seed"]

    # Data (cached across runs with the same data settings)
    dataset, train_dataset, val_dataset, test_dataset = prepare_data(
        tuple(str(y) for y in cfg["years"]), cfg["data_dir"], tuple(cfg["t_params"])
    )

    # Set seed for reproducibility (also fixes the shuffling order)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    # drop_last avoids a batch of size 1, which BatchNorm on the
    # 1x1 pooled GlobalNet branch cannot handle in training mode
    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True,
                              drop_last=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=cfg["batch_size"], shuffle=False)

    # Model: fixed TaxiBJ settings, then every DeepLGR argument found in the config
    model_kwargs = dict(
        in_channels=2,
        out_channels=2,
        height=32,
        width=32,
        pred_step=1,
        flag_global=True,
        predictor="td",
        external_dim=EXTERNAL_DIM,
        core_modulation=core_modulation,
    )
    model_kwargs.update({k: v for k, v in cfg.items() if k in MODEL_KEYS})

    os.makedirs(checkpoint_dir, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in "-_.=" else "_" for c in run_name)
    checkpoint_path = os.path.join(checkpoint_dir, f"best_{safe_name}_seed{seed}.pth")

    print(f"\n===== {run_name}, seed {seed} ({device}) =====")

    if pretrain_finetune:
        # Stage 1: Pretrain baseline without external features
        pretrain_model_kwargs = {
            **model_kwargs,
            "use_external": False,
        }
        pretrain_model = DeepLGR(**pretrain_model_kwargs).to(device)
        pretrain_ckpt = os.path.join(
            checkpoint_dir, f"pretrain_{safe_name}_seed{seed}.pth"
        )
        print("Stage 1: Pretrain (no external)")
        pretrain_model, _, pretrain_best_epoch = train_loop(
            pretrain_model,
            train_loader,
            val_loader,
            dataset,
            device,
            pretrain_ckpt,
            epochs=cfg["epochs"],
            learning_rate=cfg["lr"],
            verbose=verbose,
        )
        pretrain_state = torch.load(pretrain_ckpt, weights_only=True)

        # Stage 2: Instantiate a new model with the learned weights, and only adjust the modulation network
        finetune_model_kwargs = {
            **model_kwargs,
            "use_external": True,
            "external_dim": EXTERNAL_DIM,
        }
        model = DeepLGR(**finetune_model_kwargs).to(device)
        missing, unexpected = model.load_state_dict(pretrain_state, strict=False)

        freeze_parameters(model)
        print("\n"
            f"Stage 2: Finetuning using external variables \n"
            f"loaded pretrain epoch {pretrain_best_epoch + 1}"
            "\n"
        )
        model, history, best_epoch = train_loop(
            model,
            train_loader,
            val_loader,
            dataset,
            device,
            checkpoint_path,
            epochs=cfg["epochs"],
            learning_rate=cfg["lr"],
            verbose=verbose,
        )

    else:
        # Instantiate the model, all parameters are learnable
        model = DeepLGR(**model_kwargs).to(device)

        # Train the model
        model, history, best_epoch = train_loop(
            model,
            train_loader,
            val_loader,
            dataset,
            device,
            checkpoint_path,
            epochs=cfg["epochs"],
            learning_rate=cfg["lr"],
            verbose=verbose,
        )

    # Evaluate the best model
    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    test_mae, test_smape = evaluate(model, test_loader, dataset, device)

    print(f"[{run_name}, seed {seed}] best epoch {best_epoch + 1} | "
          f"Test MAE: {test_mae:.4f} | Test SMAPE: {test_smape:.4f}")

    return {
        "epochs": np.arange(1, cfg["epochs"] + 1),
        **{k: np.array(v) for k, v in history.items()},
        "best_epoch": best_epoch + 1,
        "test_mae": test_mae,
        "test_smape": test_smape,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_training_history(history, filename):
    epochs = history["epochs"]
    train_mae = history["train_loss"]
    val_mae = history["val_mae"]

    # Perform smoothing identical to the ablation plots
    def smooth(y, window=5):
        return uniform_filter1d(y.astype(float), size=window)

    train_smoothed = smooth(train_mae)
    val_smoothed = smooth(val_mae)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#F8F9FA')
    ax.set_facecolor('#FFFFFF')

    # Plot training MAE
    ax.plot(
        epochs,
        train_smoothed,
        color='#457B9D',
        linewidth=2,
        label='Training MAE'
    )
    ax.fill_between(
        epochs,
        np.minimum(train_smoothed, train_mae),
        np.maximum(train_smoothed, train_mae),
        alpha=0.15,
        color='#457B9D'
    )

    # Plot validation MAE
    ax.plot(
        epochs,
        val_smoothed,
        color='#E63946',
        linewidth=2,
        label='Validation MAE'
    )
    ax.fill_between(
        epochs,
        np.minimum(val_smoothed, val_mae),
        np.maximum(val_smoothed, val_mae),
        alpha=0.15,
        color='#E63946'
    )

    ax.set_title(
        'Training and Validation MAE',
        fontsize=13,
        fontweight='bold',
        pad=10
    )

    ax.set_xlabel('Epoch', fontsize=10)
    ax.set_ylabel(
        'MAE)',
        fontsize=10
    )

    # Keep the curves readable
    ax.set_ylim(
        0,
        1.15 * max(train_smoothed.max(), val_smoothed.max())
    )

    ax.legend(fontsize=9, framealpha=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle=':')

    plt.savefig(
        filename,
        dpi=150,
        bbox_inches='tight',
        facecolor=fig.get_facecolor()
    )

    print(f"Saved {filename}")
    plt.close()

# ---------------------------------------------------------------------------
# python main.py  ->  trains the baseline (DeepLGR + external, default settings)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepLGR with external features on TaxiBJ")
    parser.add_argument("--seeds", type=int, nargs="+", default=[DEFAULTS["seed"]],
                        help="one run per seed, e.g. --seeds 42 43 44")
    parser.add_argument("--years", nargs="+", default=list(DEFAULTS["years"]),
                        choices=["13", "14", "15", "16"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--data-dir", default=DEFAULTS["data_dir"])
    parser.add_argument("--no-external", action="store_true",
                        help="train the original DeepLGR without external features instead")
    parser.add_argument("--pretrain-finetune", action="store_true",
                        help="pretrain without external features, "
                             "then finetune using external features")
    parser.add_argument("--core-modulation", type=str, default=DEFAULTS["core_modulation"])
    parser.add_argument("--plot", action="store_true",
                        help="generate a training and validation MAE plot")
    args = parser.parse_args()

    if args.pretrain_finetune:
        run_name = "pretrain_finetune"
        use_external = False
    elif args.no_external:
        run_name = "deeplgr_no_external/baseline"
        use_external = False
    else:
        run_name = "deeplgr_external"
        use_external = True

    for seed in args.seeds:
        results = []

        result = train_deeplgr(
                    run_name=run_name,
                    seed=seed,
                    years=args.years,
                    epochs=args.epochs,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    data_dir=args.data_dir,
                    use_external=use_external,
                    core_modulation=args.core_modulation,
                    pretrain_finetune=args.pretrain_finetune,
                )

        results.append(result)

        if args.plot:
            filename = f"loss_over_epochs.png"

            plot_training_history(
                result,
                filename
            )

    maes = np.array([r["test_mae"] for r in results])
    smapes = np.array([r["test_smape"] for r in results])
    print(f"\n===== Summary ({run_name}, test set, original flow units) =====")
    print(f"MAE {maes.mean():.4f} ± {maes.std():.4f} | "
          f"SMAPE {smapes.mean():.4f} ± {smapes.std():.4f} | {len(results)} seed(s)")