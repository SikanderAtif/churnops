#!/usr/bin/env bash
# One-time setup for a fresh Amazon Linux 2023 EC2 instance. Run on the instance:
#   bash ec2_setup.sh
set -euo pipefail
sudo dnf install -y docker
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
echo "Docker installed. Log out and SSH back in so '$USER' can run docker without sudo."
