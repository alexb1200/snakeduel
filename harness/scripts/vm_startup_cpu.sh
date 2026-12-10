#!/bin/bash
# Installs docker and the sandbox image. Runs once at boot as root.
set -e
if ! command -v docker >/dev/null; then
  apt-get update -q && apt-get install -y -q docker.io
  systemctl enable --now docker
fi
docker pull -q python:3.12-slim
touch /var/run/snakeduel-ready
