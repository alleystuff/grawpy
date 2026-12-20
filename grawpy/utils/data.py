"""Postgres + pgvector backend for storing documents and embeddings."""

import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

DEFAULT_DATABASE_URL = "postgresql:///rag"
DEFAULT_DIM = 1536  # text-embedding-3-small
