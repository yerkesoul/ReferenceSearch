"""
config.py

Centralizes all AWS Bedrock configuration.
Credentials are never hardcoded. The boto3 client resolves them in this order:
  1. Environment variables: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN
  2. ~/.aws/credentials and ~/.aws/config (default or AWS_PROFILE-named profile)
  3. IAM instance/task role (if running on EC2 / ECS / Lambda)

Set AWS_REGION or AWS_DEFAULT_REGION in your environment to override the
region below without touching this file.
"""

import os
import boto3
from botocore.config import Config
from dotenv import load_dotenv

load_dotenv()  # loads .env from the project root if present

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
BEDROCK_MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
MAX_TOKENS       = 1024
TEMPERATURE      = 0.0   # deterministic output for reference extraction

# ---------------------------------------------------------------------------
# Region — prefers the environment variable, falls back to a safe default
# ---------------------------------------------------------------------------
AWS_REGION = (
    os.environ.get("AWS_REGION")
    or os.environ.get("AWS_DEFAULT_REGION")
    or "us-east-1"
)

# ---------------------------------------------------------------------------
# Retry / timeout settings
# ---------------------------------------------------------------------------
BOTO_CONFIG = Config(
    region_name=AWS_REGION,
    retries={"max_attempts": 3, "mode": "adaptive"},
    connect_timeout=10,
    read_timeout=60,
)

# ---------------------------------------------------------------------------
# Client — supports both standard AWS credentials and AWS_BEARER_TOKEN_BEDROCK
# ---------------------------------------------------------------------------
_bearer_token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")

if _bearer_token:
    bedrock_client = boto3.client(
        "bedrock-runtime",
        config=BOTO_CONFIG,
        aws_access_key_id="dummy",
        aws_secret_access_key="dummy",
        aws_session_token=_bearer_token,
    )
else:
    bedrock_client = boto3.client("bedrock-runtime", config=BOTO_CONFIG)