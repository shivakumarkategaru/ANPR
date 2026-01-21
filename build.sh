#!/usr/bin/env bash
# Install system dependencies for ANPR
apt-get update
apt-get install -y tesseract-ocr
apt-get install -y libgl1-mesa-glx

# Install Python dependencies
pip install -r WebbApp/requirements.txt
