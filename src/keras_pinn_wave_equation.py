"""
Solving the one-dimensional wave equation using a Keras-based PINN.

Problem:
    u_tt = c^2 u_xx,       0 <= x <= 1, 0 <= t <= 1
    u(0,t) = 0
    u(1,t) = 0
    u(x,0) = sin(pi x)
    u_t(x,0) = 0

Exact solution for c = 1:
    u(x,t) = sin(pi x) cos(pi t)

The script prints the output at each main step and stores all generated
tables, plots, logs, predictions, and the trained model in ../output.
"""

import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["MPLCONFIGDIR"] = str(OUTPUT_DIR / "matplotlib_cache")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf


# ------------------------------------------------------------
# Step 1: Basic settings
# ------------------------------------------------------------

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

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


def exact_solution(x, t):
    return np.sin(np.pi * x) * np.cos(np.pi * t)


def initial_displacement(x):
    return np.sin(np.pi * x)


def make_model():
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(2,)),
            tf.keras.layers.Dense(64, activation="tanh"),
            tf.keras.layers.Dense(64, activation="tanh"),
            tf.keras.layers.Dense(64, activation="tanh"),
            tf.keras.layers.Dense(1),
        ]
    )
    return model


def sample_training_points():
    # Interior collocation points: PDE is enforced here.
    x_f = np.random.uniform(x_min, x_max, (N_INTERIOR, 1))
    t_f = np.random.uniform(t_min, t_max, (N_INTERIOR, 1))
    X_f = np.hstack([x_f, t_f]).astype(np.float32)

    # Boundary points: both fixed ends are enforced here.
    t_b = np.random.uniform(t_min, t_max, (N_BOUNDARY, 1))
    x_left = np.zeros((N_BOUNDARY, 1))
    x_right = np.ones((N_BOUNDARY, 1))
    X_b_left = np.hstack([x_left, t_b]).astype(np.float32)
    X_b_right = np.hstack([x_right, t_b]).astype(np.float32)
    y_b = np.zeros((N_BOUNDARY, 1), dtype=np.float32)

    # Initial points: initial displacement and initial velocity are enforced.
    x_i = np.random.uniform(x_min, x_max, (N_INITIAL, 1))
    t_i = np.zeros((N_INITIAL, 1))
    X_i = np.hstack([x_i, t_i]).astype(np.float32)
    y_i = initial_displacement(x_i).astype(np.float32)

    return X_f, X_b_left, X_b_right, y_b, X_i, y_i


def compute_pde_residual(model, X):
    X = tf.convert_to_tensor(X, dtype=tf.float32)

    with tf.GradientTape(persistent=True) as tape2:
        tape2.watch(X)
        with tf.GradientTape(persistent=True) as tape1:
            tape1.watch(X)
            u = model(X, training=True)

        first_derivatives = tape1.gradient(u, X)
        u_x = first_derivatives[:, 0:1]
        u_t = first_derivatives[:, 1:2]

    u_xx = tape2.gradient(u_x, X)[:, 0:1]
    u_tt = tape2.gradient(u_t, X)[:, 1:2]

    del tape1
    del tape2

    residual = u_tt - (c**2) * u_xx
    return residual


def compute_initial_velocity(model, X_i):
    X_i = tf.convert_to_tensor(X_i, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(X_i)
        u_i = model(X_i, training=True)

    derivative = tape.gradient(u_i, X_i)
    u_t_i = derivative[:, 1:2]
    return u_t_i


@tf.function
def train_one_step(model, optimizer, X_f, X_b_left, X_b_right, y_b, X_i, y_i):
    with tf.GradientTape() as tape:
        residual = compute_pde_residual(model, X_f)
        loss_pde = tf.reduce_mean(tf.square(residual))

        u_left = model(X_b_left, training=True)
        u_right = model(X_b_right, training=True)
        loss_boundary = tf.reduce_mean(tf.square(u_left - y_b))
        loss_boundary += tf.reduce_mean(tf.square(u_right - y_b))

        u_initial = model(X_i, training=True)
        loss_initial_displacement = tf.reduce_mean(tf.square(u_initial - y_i))

        u_t_initial = compute_initial_velocity(model, X_i)
        loss_initial_velocity = tf.reduce_mean(tf.square(u_t_initial))

        total_loss = (
            loss_pde
            + loss_boundary
            + loss_initial_displacement
            + loss_initial_velocity
        )

    gradients = tape.gradient(total_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    return (
        total_loss,
        loss_pde,
        loss_boundary,
        loss_initial_displacement,
        loss_initial_velocity,
    )


def evaluate_on_grid(model):
    x = np.linspace(x_min, x_max, N_TEST)
    t = np.linspace(t_min, t_max, N_TEST)
    X_grid, T_grid = np.meshgrid(x, t)

    X_test = np.column_stack([X_grid.ravel(), T_grid.ravel()]).astype(np.float32)
    u_pred = model.predict(X_test, verbose=0).reshape(N_TEST, N_TEST)
    u_exact = exact_solution(X_grid, T_grid)
    error = u_pred - u_exact

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    relative_l2 = np.linalg.norm(error.ravel()) / np.linalg.norm(u_exact.ravel())
    max_error = np.max(np.abs(error))

    return x, t, X_grid, T_grid, u_pred, u_exact, error, mae, rmse, relative_l2, max_error


def save_model_summary(model):
    summary_path = OUTPUT_DIR / "keras_pinn_model_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))
    return summary_path


def save_training_points_plot(X_f, X_b_left, X_b_right, X_i):
    plt.figure(figsize=(7, 5))
    plt.scatter(X_f[:, 0], X_f[:, 1], s=8, alpha=0.25, label="Interior points")
    plt.scatter(X_b_left[:, 0], X_b_left[:, 1], s=14, label="Boundary x=0")
    plt.scatter(X_b_right[:, 0], X_b_right[:, 1], s=14, label="Boundary x=1")
    plt.scatter(X_i[:, 0], X_i[:, 1], s=14, label="Initial points")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("Training Points for PINN")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    plt.tight_layout()
    path = OUTPUT_DIR / "training_points.png"
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def save_loss_plot(history):
    plt.figure(figsize=(8, 5))
    plt.semilogy(history["epoch"], history["total_loss"], label="Total loss")
    plt.semilogy(history["epoch"], history["pde_loss"], label="PDE loss")
    plt.semilogy(history["epoch"], history["boundary_loss"], label="Boundary loss")
    plt.semilogy(
        history["epoch"],
        history["initial_displacement_loss"],
        label="Initial displacement loss",
    )
    plt.semilogy(
        history["epoch"],
        history["initial_velocity_loss"],
        label="Initial velocity loss",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("PINN Training Loss")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    path = OUTPUT_DIR / "training_loss_curve.png"
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def save_solution_plots(x, t, X_grid, T_grid, u_pred, u_exact, error):
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X_grid, T_grid, u_pred, cmap="viridis", linewidth=0)
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("u_pred")
    ax.set_title("PINN Predicted Solution")
    fig.tight_layout()
    surface_path = OUTPUT_DIR / "predicted_solution_surface.png"
    plt.savefig(surface_path, dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    for selected_t in [0.0, 0.25, 0.50, 0.75, 1.0]:
        index = int(round(selected_t * (N_TEST - 1)))
        plt.plot(x, u_exact[index, :], linewidth=2, label=f"Exact t={selected_t:.2f}")
        plt.plot(x, u_pred[index, :], "--", linewidth=2, label=f"PINN t={selected_t:.2f}")
    plt.xlabel("x")
    plt.ylabel("u(x,t)")
    plt.title("Exact and PINN Solutions at Selected Times")
    plt.grid(True, alpha=0.25)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    slices_path = OUTPUT_DIR / "solution_slices.png"
    plt.savefig(slices_path, dpi=300)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.imshow(
        np.abs(error),
        origin="lower",
        extent=[x_min, x_max, t_min, t_max],
        aspect="auto",
        cmap="magma",
    )
    plt.colorbar(label="Absolute error")
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title("Absolute Error Heatmap")
    plt.tight_layout()
    error_path = OUTPUT_DIR / "absolute_error_heatmap.png"
    plt.savefig(error_path, dpi=300)
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.scatter(u_exact.ravel(), u_pred.ravel(), s=8, alpha=0.35, color="blue")
    min_value = min(u_exact.min(), u_pred.min())
    max_value = max(u_exact.max(), u_pred.max())
    plt.plot([min_value, max_value], [min_value, max_value], color="red", linewidth=2)
    plt.xlabel("Exact u")
    plt.ylabel("Predicted u")
    plt.title("Exact vs PINN Prediction")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    scatter_path = OUTPUT_DIR / "exact_vs_predicted_scatter.png"
    plt.savefig(scatter_path, dpi=300)
    plt.close()

    return surface_path, slices_path, error_path, scatter_path


def main():
    log_lines = []

    def log(message):
        print(message)
        log_lines.append(str(message))

    print_step("Step 1: Project folders")
    log(f"Code folder   : {SCRIPT_DIR}")
    log(f"Output folder : {OUTPUT_DIR}")
    log(f"Writeup folder: {PROJECT_DIR / 'writeup'}")

    print_step("Step 2: Problem definition")
    log("Equation       : u_tt = c^2 u_xx")
    log("Domain         : 0 <= x <= 1, 0 <= t <= 1")
    log("Wave speed     : c = 1")
    log("Boundary       : u(0,t)=0 and u(1,t)=0")
    log("Initial shape  : u(x,0)=sin(pi x)")
    log("Initial velocity: u_t(x,0)=0")
    log("Exact solution : u(x,t)=sin(pi x) cos(pi t)")

    print_step("Step 3: Generate training points")
    X_f, X_b_left, X_b_right, y_b, X_i, y_i = sample_training_points()
    log(f"Interior collocation points : {X_f.shape}")
    log(f"Left boundary points        : {X_b_left.shape}")
    log(f"Right boundary points       : {X_b_right.shape}")
    log(f"Initial-condition points    : {X_i.shape}")

    points_plot_path = save_training_points_plot(X_f, X_b_left, X_b_right, X_i)
    log(f"Saved training-point plot: {points_plot_path}")

    print_step("Step 4: Build Keras neural network")
    model = make_model()
    model_summary_path = save_model_summary(model)
    log(model.summary())
    log(f"Saved model summary: {model_summary_path}")

    print_step("Step 5: Train the PINN")
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    X_f_tf = tf.convert_to_tensor(X_f, dtype=tf.float32)
    X_b_left_tf = tf.convert_to_tensor(X_b_left, dtype=tf.float32)
    X_b_right_tf = tf.convert_to_tensor(X_b_right, dtype=tf.float32)
    y_b_tf = tf.convert_to_tensor(y_b, dtype=tf.float32)
    X_i_tf = tf.convert_to_tensor(X_i, dtype=tf.float32)
    y_i_tf = tf.convert_to_tensor(y_i, dtype=tf.float32)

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
            X_f_tf,
            X_b_left_tf,
            X_b_right_tf,
            y_b_tf,
            X_i_tf,
            y_i_tf,
        )

        total_loss, loss_pde, loss_boundary, loss_initial_u, loss_initial_ut = losses

        history["epoch"].append(epoch)
        history["total_loss"].append(float(total_loss.numpy()))
        history["pde_loss"].append(float(loss_pde.numpy()))
        history["boundary_loss"].append(float(loss_boundary.numpy()))
        history["initial_displacement_loss"].append(float(loss_initial_u.numpy()))
        history["initial_velocity_loss"].append(float(loss_initial_ut.numpy()))

        if epoch == 1 or epoch % PRINT_EVERY == 0 or epoch == EPOCHS:
            log(
                "Epoch "
                f"{epoch:5d} | total={total_loss.numpy():.6e} "
                f"| PDE={loss_pde.numpy():.6e} "
                f"| BC={loss_boundary.numpy():.6e} "
                f"| IC_u={loss_initial_u.numpy():.6e} "
                f"| IC_ut={loss_initial_ut.numpy():.6e}"
            )

    history_df = pd.DataFrame(history)
    history_path = OUTPUT_DIR / "training_history.csv"
    history_df.to_csv(history_path, index=False)
    log(f"Saved training history: {history_path}")

    loss_plot_path = save_loss_plot(history)
    log(f"Saved loss plot: {loss_plot_path}")

    print_step("Step 6: Evaluate the trained PINN")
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

    metrics_df = pd.DataFrame(
        {
            "metric": ["MAE", "RMSE", "Relative L2", "Max absolute error"],
            "value": [mae, rmse, relative_l2, max_error],
        }
    )
    metrics_path = OUTPUT_DIR / "evaluation_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    log(f"Saved metrics table: {metrics_path}")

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
    predictions_path = OUTPUT_DIR / "predictions_on_grid.csv"
    predictions_df.to_csv(predictions_path, index=False)
    log(f"Saved prediction table: {predictions_path}")

    print_step("Step 7: Save plots")
    plot_paths = save_solution_plots(x, t, X_grid, T_grid, u_pred, u_exact, error)
    for path in plot_paths:
        log(f"Saved plot: {path}")

    print_step("Step 8: Save trained Keras model and run log")
    model_path = OUTPUT_DIR / "keras_pinn_wave_equation_model.keras"
    model.save(model_path)
    log(f"Saved trained model: {model_path}")

    log_path = OUTPUT_DIR / "run_log.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"Saved run log: {log_path}")

    print_step("Finished")
    print("All generated files are stored in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
