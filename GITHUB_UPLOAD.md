# Uploading This Project to GitHub

This folder is already arranged as a GitHub-ready repository. You can upload it in either of the following ways.

## Option 1: GitHub Website

1. Create a new repository on GitHub, for example `wave-equation-pinn`.
2. Upload all files and folders from this directory:

   ```text
   PINN/wave-equation-pinn-github/
   ```

3. After upload, edit `CITATION.cff` and replace:

   ```text
   https://github.com/USERNAME/wave-equation-pinn
   ```

   with the actual GitHub repository URL.

## Option 2: Command Line

From inside this directory, run:

```bash
git init
git add .
git commit -m "Add reproducible PINN wave equation code and results"
git branch -M main
git remote add origin https://github.com/USERNAME/wave-equation-pinn.git
git push -u origin main
```

Replace `USERNAME` with your GitHub username or organization name.

## Suggested Repository Description

```text
Reproducible PyTorch and Keras code, plots, tables, and trained models for solving the one-dimensional wave equation using Physics-Informed Neural Networks.
```

## Suggested Topics

```text
physics-informed-neural-networks
pinn
wave-equation
pytorch
keras
scientific-machine-learning
partial-differential-equations
computational-physics
```
