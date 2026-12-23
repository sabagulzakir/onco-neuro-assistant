"""Tests never touch the real online database, even when .env has its address."""

import os

os.environ["DATABASE_URL"] = ""
