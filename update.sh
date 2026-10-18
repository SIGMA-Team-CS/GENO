#!/bin/bash

echo "Checking if env exists..."
python3 -m venv venv

echo "Saving a snapshot in requirements.txt"
venv/bin/pip freeze > requirements.txt