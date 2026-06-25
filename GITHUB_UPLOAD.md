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

For this repository, the remote URL is:

```bash
https://github.com/Subir-AVC/PINN.git
```

If Git asks for credentials, use your GitHub username and a GitHub Personal Access Token instead of your account password. GitHub no longer accepts account passwords for command-line HTTPS pushes.

## Current Local Push Commands

The local repository has already been initialized and committed. To push it from this machine after authentication is available, run:

```bash
cd "/media/subir/Expansion/Ubuntu/PINN/wave-equation-pinn-github"
git push -u origin main
```

If HTTPS authentication does not open an interactive prompt in your terminal, create a Personal Access Token on GitHub with repository write permission and use one of these safer routes:

```bash
git remote set-url origin https://github.com/Subir-AVC/PINN.git
git push -u origin main
```

or configure SSH authentication on the machine and then use:

```bash
git remote set-url origin git@github.com:Subir-AVC/PINN.git
git push -u origin main
```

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
