"""
Beginner-level PyTorch code for solving the 1D wave equation using a PINN.

Problem:
    u_tt = c^2 u_xx,       0 <= x <= 1, 0 <= t <= 1
    u(0,t) = 0
    u(1,t) = 0
    u(x,0) = sin(pi x)
    u_t(x,0) = 0

Exact solution for c = 1:
    u(x,t) = sin(pi x) cos(pi t)

All outputs are saved in ../output with filenames beginning with "pytorch_".
"""

import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["MPLCONFIGDIR"] = str(OUTPUT_DIR / "matplotlib_cache")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch

FIG_DPI = 600

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.4,
        "savefig.dpi": FIG_DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)


# ------------------------------------------------------------
# Step 1: Basic settings
# ------------------------------------------------------------

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

c = 1.0
x_min, x_max = 0.0, 1.0
t_min, t_max = 0.0, 1.0

N_INTERIOR = 2500
N_BOUNDARY = 300
N_INITIAL = 300
N_TEST = 121
EPOCHS = 3000
LEARNING_RATE = 0.001
PRINT_EVERY = 300


def print_step(message):
    print("\n" + "=" * 72)
    print(message)
    print("=" * 72)


def exact_solution_numpy(x, t):
    return np.sin(np.pi * x) * np.cos(np.pi * t)


def initial_displacement_numpy(x):
    return np.sin(np.pi * x)


def make_model():
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 1),
    )
    return model.to(device)


def sample_training_points():
    # Interior collocation points: the PDE is enforced here.
    x_f = np.random.uniform(x_min, x_max, (N_INTERIOR, 1))
    t_f = np.random.uniform(t_min, t_max, (N_INTERIOR, 1))
    X_f = np.hstack([x_f, t_f]).astype(np.float32)

    # Boundary points: the two fixed endpoints are enforced here.
    t_b = np.random.uniform(t_min, t_max, (N_BOUNDARY, 1))
    x_left = np.zeros((N_BOUNDARY, 1))
    x_right = np.ones((N_BOUNDARY, 1))
    X_b_left = np.hstack([x_left, t_b]).astype(np.float32)
    X_b_right = np.hstack([x_right, t_b]).astype(np.float32)
    y_b = np.zeros((N_BOUNDARY, 1), dtype=np.float32)

    # Initial points: initial displacement and velocity are enforced here.
    x_i = np.random.uniform(x_min, x_max, (N_INITIAL, 1))
    t_i = np.zeros((N_INITIAL, 1))
    X_i = np.hstack([x_i, t_i]).astype(np.float32)
    y_i = initial_displacement_numpy(x_i).astype(np.float32)

    return X_f, X_b_left, X_b_right, y_b, X_i, y_i


def to_tensor(array, needs_grad=False):
    tensor = torch.tensor(array, dtype=torch.float32, device=device)
    tensor.requires_grad_(needs_grad)
    return tensor


def compute_pde_residual(model, X):
    # X has two columns: x and t.
    X.requires_grad_(True)
    u = model(X)

    first_derivatives = torch.autograd.grad(
        outputs=u,
        inputs=X,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
    )[0]

    u_x = first_derivatives[:, 0:1]
    u_t = first_derivatives[:, 1:2]

    second_derivative_x = torch.autograd.grad(
        outputs=u_x,
        inputs=X,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
    )[0]

    second_derivative_t = torch.autograd.grad(
        outputs=u_t,
        inputs=X,
        grad_outputs=torch.ones_like(u_t),
        create_graph=True,
    )[0]

    u_xx = second_derivative_x[:, 0:1]
    u_tt = second_derivative_t[:, 1:2]

    residual = u_tt - (c**2) * u_xx
    return residual


def compute_initial_velocity(model, X_i):
    X_i.requires_grad_(True)
    u_i = model(X_i)

    derivative = torch.autograd.grad(
        outputs=u_i,
        inputs=X_i,
        grad_outputs=torch.ones_like(u_i),
        create_graph=True,
    )[0]

    u_t_i = derivative[:, 1:2]
    return u_t_i


def train_one_step(model, optimizer, X_f, X_b_left, X_b_right, y_b, X_i, y_i):
    optimizer.zero_grad()

    residual = compute_pde_residual(model, X_f)
    loss_pde = torch.mean(residual**2)

    u_left = model(X_b_left)
    u_right = model(X_b_right)
    loss_boundary = torch.mean((u_left - y_b) ** 2)
    loss_boundary = loss_boundary + torch.mean((u_right - y_b) ** 2)

    u_initial = model(X_i)
    loss_initial_displacement = torch.mean((u_initial - y_i) ** 2)

    u_t_initial = compute_initial_velocity(model, X_i)
    loss_initial_velocity = torch.mean(u_t_initial**2)

    total_loss = (
        loss_pde
        + loss_boundary
        + loss_initial_displacement
        + loss_initial_velocity
    )

    total_loss.backward()
    optimizer.step()

    return (
        total_loss.item(),
        loss_pde.item(),
        loss_boundary.item(),
        loss_initial_displacement.item(),
        loss_initial_velocity.item(),
    )


def evaluate_on_grid(model):
    x = np.linspace(x_min, x_max, N_TEST)
    t = np.linspace(t_min, t_max, N_TEST)
    X_grid, T_grid = np.meshgrid(x, t)

    X_test = np.column_stack([X_grid.ravel(), T_grid.ravel()]).astype(np.float32)
    X_test_tensor = to_tensor(X_test, needs_grad=False)

    model.eval()
    with torch.no_grad():
        u_pred = model(X_test_tensor).cpu().numpy().reshape(N_TEST, N_TEST)
    model.train()

    u_exact = exact_solution_numpy(X_grid, T_grid)
    error = u_pred - u_exact

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    relative_l2 = np.linalg.norm(error.ravel()) / np.linalg.norm(u_exact.ravel())
    max_error = np.max(np.abs(error))

    return x, t, X_grid, T_grid, u_pred, u_exact, error, mae, rmse, relative_l2, max_error


def save_model_summary(model):
    path = OUTPUT_DIR / "pytorch_pinn_model_summary.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(model))
        f.write("\n\n")
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        f.write(f"Total parameters: {total_params}\n")
        f.write(f"Trainable parameters: {trainable_params}\n")
    return path


def save_training_points_plot(X_f, X_b_left, X_b_right, X_i):
    plt.figure(figsize=(7, 5))
    plt.scatter(X_f[:, 0], X_f[:, 1], s=8, alpha=0.25, label="Interior points")
    plt.scatter(X_b_left[:, 0], X_b_left[:, 1], s=14, label="Boundary x=0")
    plt.scatter(X_b_right[:, 0], X_b_right[:, 1], s=14, label="Boundary x=1")
    plt.scatter(X_i[:, 0], X_i[:, 1], s=14, label="Initial points")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("Training Points for PyTorch PINN")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    plt.tight_layout()
    path = OUTPUT_DIR / "pytorch_training_points.png"
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def save_loss_plot(history):
    plt.figure(figsize=(6.4, 4.0))
    plt.semilogy(history["epoch"], history["total_loss"], label="Total loss", color="black")
    plt.semilogy(history["epoch"], history["pde_loss"], label="PDE loss", color="#0072B2")
    plt.semilogy(
        history["epoch"],
        history["boundary_loss"],
        label="Boundary loss",
        color="#009E73",
    )
    plt.semilogy(
        history["epoch"],
        history["initial_displacement_loss"],
        label="Initial displacement loss",
        color="#D55E00",
    )
    plt.semilogy(
        history["epoch"],
        history["initial_velocity_loss"],
        label="Initial velocity loss",
        color="#CC79A7",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, which="both", alpha=0.25, linewidth=0.5)
    plt.legend(frameon=True, edgecolor="0.7", loc="upper right")
    plt.tight_layout()
    path = OUTPUT_DIR / "pytorch_training_loss_curve.png"
    plt.savefig(path, dpi=FIG_DPI)
    plt.close()
    return path


def save_solution_plots(x, X_grid, T_grid, u_pred, u_exact, error):
    fig = plt.figure(figsize=(6.4, 4.4))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        X_grid,
        T_grid,
        u_pred,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel(r"$u_\theta(x,t)$")
    ax.view_init(elev=24, azim=-58)
    fig.tight_layout()
    surface_path = OUTPUT_DIR / "pytorch_predicted_solution_surface.png"
    plt.savefig(surface_path, dpi=FIG_DPI)
    plt.close()

    plt.figure(figsize=(6.4, 4.0))
    colors = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
    selected_times = [0.0, 0.25, 0.50, 0.75, 1.0]
    for selected_t in selected_times:
        index = int(round(selected_t * (N_TEST - 1)))
        color = colors[int(round(selected_t * 4))]
        plt.plot(
            x,
            u_exact[index, :],
            color=color,
            linestyle="-",
        )
        plt.plot(
            x,
            u_pred[index, :],
            color=color,
            linestyle="--",
        )
    plt.xlabel("x")
    plt.ylabel(r"$u(x,t)$")
    plt.grid(True, alpha=0.25, linewidth=0.5)
    ax = plt.gca()
    time_handles = [
        Line2D([0], [0], color=color, lw=1.4, label=rf"$t={time_value:.2f}$")
        for color, time_value in zip(colors, selected_times)
    ]
    style_handles = [
        Line2D([0], [0], color="0.2", lw=1.4, linestyle="-", label="Exact"),
        Line2D([0], [0], color="0.2", lw=1.4, linestyle="--", label="PINN"),
    ]
    legend_time = ax.legend(
        handles=time_handles,
        ncol=1,
        frameon=True,
        edgecolor="0.7",
        loc="center right",
        handlelength=2.0,
        title="Time",
        title_fontsize=8,
    )
    ax.add_artist(legend_time)
    ax.legend(
        handles=style_handles,
        ncol=2,
        frameon=False,
        loc="lower left",
        handlelength=2.0,
    )
    plt.tight_layout()
    slices_path = OUTPUT_DIR / "pytorch_solution_slices.png"
    plt.savefig(slices_path, dpi=FIG_DPI)
    plt.close()

    plt.figure(figsize=(6.2, 4.0))
    im = plt.imshow(
        np.abs(error),
        origin="lower",
        extent=[x_min, x_max, t_min, t_max],
        aspect="auto",
        cmap="viridis",
    )
    cbar = plt.colorbar(im)
    cbar.set_label("Absolute error")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.tight_layout()
    error_path = OUTPUT_DIR / "pytorch_absolute_error_heatmap.png"
    plt.savefig(error_path, dpi=FIG_DPI)
    plt.close()

    plt.figure(figsize=(5.2, 5.0))
    sample_count = min(1200, u_exact.size)
    sample_indices = np.linspace(0, u_exact.size - 1, sample_count, dtype=int)
    plt.scatter(
        u_exact.ravel()[sample_indices],
        u_pred.ravel()[sample_indices],
        s=14,
        alpha=0.50,
        color="#0072B2",
        edgecolors="none",
        label="Sampled PINN prediction points",
    )
    min_value = min(u_exact.min(), u_pred.min())
    max_value = max(u_exact.max(), u_pred.max())
    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        color="#D55E00",
        linewidth=1.6,
        label="Ideal prediction line",
    )
    plt.xlabel(r"Exact $u$")
    plt.ylabel(r"Predicted $u_\theta$")
    plt.grid(True, alpha=0.25, linewidth=0.5)
    plt.legend(loc="upper left", frameon=True, edgecolor="0.7")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    scatter_path = OUTPUT_DIR / "pytorch_exact_vs_predicted_scatter.png"
    plt.savefig(scatter_path, dpi=FIG_DPI)
    plt.close()

    return surface_path, slices_path, error_path, scatter_path


def main():
    log_lines = []

    def log(message):
        print(message)
        log_lines.append(str(message))

    print_step("Step 1: Project folders and device")
    log(f"Code folder   : {SCRIPT_DIR}")
    log(f"Output folder : {OUTPUT_DIR}")
    log(f"Writeup folder: {PROJECT_DIR / 'writeup'}")
    log(f"PyTorch device: {device}")

    print_step("Step 2: Problem definition")
    log("Equation        : u_tt = c^2 u_xx")
    log("Domain          : 0 <= x <= 1, 0 <= t <= 1")
    log("Wave speed      : c = 1")
    log("Boundary        : u(0,t)=0 and u(1,t)=0")
    log("Initial shape   : u(x,0)=sin(pi x)")
    log("Initial velocity: u_t(x,0)=0")
    log("Exact solution  : u(x,t)=sin(pi x) cos(pi t)")

    print_step("Step 3: Generate training points")
    X_f, X_b_left, X_b_right, y_b, X_i, y_i = sample_training_points()
    log(f"Interior collocation points : {X_f.shape}")
    log(f"Left boundary points        : {X_b_left.shape}")
    log(f"Right boundary points       : {X_b_right.shape}")
    log(f"Initial-condition points    : {X_i.shape}")
    log(f"Saved training-point plot: {save_training_points_plot(X_f, X_b_left, X_b_right, X_i)}")

    print_step("Step 4: Build PyTorch neural network")
    model = make_model()
    summary_path = save_model_summary(model)
    log(model)
    log(f"Saved model summary: {summary_path}")

    print_step("Step 5: Convert data to tensors")
    X_f_tensor = to_tensor(X_f, needs_grad=True)
    X_b_left_tensor = to_tensor(X_b_left)
    X_b_right_tensor = to_tensor(X_b_right)
    y_b_tensor = to_tensor(y_b)
    X_i_tensor = to_tensor(X_i, needs_grad=True)
    y_i_tensor = to_tensor(y_i)
    log("All training arrays have been converted to PyTorch tensors.")

    print_step("Step 6: Train the PINN")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {
        "epoch": [],
        "total_loss": [],
        "pde_loss": [],
        "boundary_loss": [],
        "initial_displacement_loss": [],
        "initial_velocity_loss": [],
    }

    for epoch in range(1, EPOCHS + 1):
        losses = train_one_step(
            model,
            optimizer,
            X_f_tensor,
            X_b_left_tensor,
            X_b_right_tensor,
            y_b_tensor,
            X_i_tensor,
            y_i_tensor,
        )

        total_loss, loss_pde, loss_boundary, loss_initial_u, loss_initial_ut = losses

        history["epoch"].append(epoch)
        history["total_loss"].append(total_loss)
        history["pde_loss"].append(loss_pde)
        history["boundary_loss"].append(loss_boundary)
        history["initial_displacement_loss"].append(loss_initial_u)
        history["initial_velocity_loss"].append(loss_initial_ut)

        if epoch == 1 or epoch % PRINT_EVERY == 0 or epoch == EPOCHS:
            log(
                "Epoch "
                f"{epoch:5d} | total={total_loss:.6e} "
                f"| PDE={loss_pde:.6e} "
                f"| BC={loss_boundary:.6e} "
                f"| IC_u={loss_initial_u:.6e} "
                f"| IC_ut={loss_initial_ut:.6e}"
            )

    history_path = OUTPUT_DIR / "pytorch_training_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)
    log(f"Saved training history: {history_path}")

    loss_plot_path = save_loss_plot(history)
    log(f"Saved loss plot: {loss_plot_path}")

    print_step("Step 7: Evaluate the trained PINN")
    (
        x,
        t,
        X_grid,
        T_grid,
        u_pred,
        u_exact,
        error,
        mae,
        rmse,
        relative_l2,
        max_error,
    ) = evaluate_on_grid(model)

    log(f"MAE         : {mae:.6e}")
    log(f"RMSE        : {rmse:.6e}")
    log(f"Relative L2 : {relative_l2:.6e}")
    log(f"Max error   : {max_error:.6e}")

    metrics_path = OUTPUT_DIR / "pytorch_evaluation_metrics.csv"
    metrics_df = pd.DataFrame(
        {
            "metric": ["MAE", "RMSE", "Relative L2", "Max absolute error"],
            "value": [mae, rmse, relative_l2, max_error],
        }
    )
    metrics_df.to_csv(metrics_path, index=False)
    log(f"Saved metrics table: {metrics_path}")

    predictions_path = OUTPUT_DIR / "pytorch_predictions_on_grid.csv"
    predictions_df = pd.DataFrame(
        {
            "x": X_grid.ravel(),
            "t": T_grid.ravel(),
            "u_exact": u_exact.ravel(),
            "u_pred": u_pred.ravel(),
            "error": error.ravel(),
            "absolute_error": np.abs(error.ravel()),
        }
    )
    predictions_df.to_csv(predictions_path, index=False)
    log(f"Saved prediction table: {predictions_path}")

    print_step("Step 8: Save plots")
    for path in save_solution_plots(x, X_grid, T_grid, u_pred, u_exact, error):
        log(f"Saved plot: {path}")

    print_step("Step 9: Save trained model and run log")
    model_path = OUTPUT_DIR / "pytorch_pinn_wave_equation_model.pt"
    torch.save(model.state_dict(), model_path)
    log(f"Saved trained model state dictionary: {model_path}")

    log_path = OUTPUT_DIR / "pytorch_run_log.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"Saved run log: {log_path}")

    print_step("Finished")
    print("All PyTorch outputs are stored in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
