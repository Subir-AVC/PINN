# Solving the One-Dimensional Wave Equation with PINNs

This repository contains the complete reproducible code, generated plots, and numerical tables for a Physics-Informed Neural Network (PINN) solution of the one-dimensional wave equation

```text
u_tt = c^2 u_xx,       0 <= x <= 1, 0 <= t <= 1,
u(0,t) = 0,            u(1,t) = 0,
u(x,0) = sin(pi x),    u_t(x,0) = 0.
```

For the case `c = 1`, the analytical solution used for validation is

```text
u(x,t) = sin(pi x) cos(pi t).
```

The main implementation is written in PyTorch and trains a neural network approximation `u_theta(x,t)` using the PDE residual, boundary conditions, and initial conditions.

## Repository Structure

```text
.
├── src/
│   ├── pytorch_pinn_wave_equation.py
│   └── keras_pinn_wave_equation.py
├── notebooks/
│   └── wave_equation_pinn_step_by_step.ipynb
├── figures/
│   ├── pytorch_training_loss_curve.png
│   ├── pytorch_predicted_solution_surface.png
│   ├── pytorch_solution_slices.png
│   ├── pytorch_absolute_error_heatmap.png
│   ├── pytorch_exact_vs_predicted_scatter.png
│   ├── pytorch_training_points.png
│   ├── vibrating_string_boundary_conditions.png
│   └── neural_network_pinn_schematic.png
├── tables/
│   ├── pytorch_evaluation_metrics.csv
│   ├── pytorch_training_history.csv
│   ├── pytorch_predictions_on_grid.csv
│   ├── pytorch_pinn_model_summary.txt
│   └── pytorch_run_log.txt
└── models/
    ├── pytorch_pinn_wave_equation_model.pt
    └── keras_pinn_wave_equation_model.keras
```

## Quick Start

Create a Python environment and install the required packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the PyTorch implementation:

```bash
python src/pytorch_pinn_wave_equation.py
```

The script trains the PINN, evaluates it on a regular grid, and writes all outputs to an `output/` folder.

## Main Outputs

The PyTorch script generates:

- `pytorch_training_history.csv`: total loss and component losses over epochs.
- `pytorch_evaluation_metrics.csv`: MAE, RMSE, relative L2 error, and maximum absolute error.
- `pytorch_predictions_on_grid.csv`: exact solution, PINN prediction, and pointwise error over the evaluation grid.
- `pytorch_training_loss_curve.png`: training loss and loss components.
- `pytorch_predicted_solution_surface.png`: learned displacement surface `u_theta(x,t)`.
- `pytorch_solution_slices.png`: exact and PINN solutions at selected times.
- `pytorch_absolute_error_heatmap.png`: pointwise absolute error.
- `pytorch_exact_vs_predicted_scatter.png`: exact values against PINN predictions.

## Reproducibility Notes

The PyTorch code uses a fixed random seed:

```python
SEED = 42
```

Small numerical differences may still occur across hardware, PyTorch versions, or CPU/GPU execution.

The figures in `figures/` were generated from the saved results using a publication-style Matplotlib configuration with serif fonts, high resolution, and restrained legends.

## Generative AI Disclosure

The conceptual figures `vibrating_string_boundary_conditions.png` and `neural_network_pinn_schematic.png` were generated with the assistance of ChatGPT, OpenAI, under author guidance. The author reviewed, selected, and approved these figures.

All numerical plots and tables were generated from the Python code and saved model outputs.

## Citation

If this repository is useful in your work, please cite it using the metadata in `CITATION.cff`.

## Uploading to GitHub

See `GITHUB_UPLOAD.md` for step-by-step upload instructions.

## License

This repository is released under the MIT License. See `LICENSE` for details.
