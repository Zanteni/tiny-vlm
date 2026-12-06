"""
Kaggle notebook setup: install the package, W&B login from Kaggle Secrets,
dataset generation. Run once per session, in a notebook cell:

    !python scripts/kaggle_setup.py

Prerequisite: Add-ons -> Secrets -> add WANDB_API_KEY (and attach it to
the notebook). Internet must be ON (Settings) for W&B to sync.
"""
import os
import subprocess
import sys
from pathlib import Path

DATA = Path("/kaggle/working/data")


def install():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", ".[wandb]"], check=True)


def wandb_login():
    from kaggle_secrets import UserSecretsClient   # only exists on Kaggle
    key = UserSecretsClient().get_secret("WANDB_API_KEY")
    subprocess.run([sys.executable, "-m", "wandb", "login", "--relogin", key], check=True)


def generate_data():
    # fixed seed & splits from the brief; skip if already generated this session
    if (DATA / "meta.json").exists():
        print(f"data already at {DATA}")
        return
    subprocess.run([sys.executable, "-m", "tinyvlm.cli.data", "--out-dir", str(DATA)], check=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    install()
    wandb_login()
    generate_data()
