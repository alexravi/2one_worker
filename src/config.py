import os
from dotenv import load_dotenv

load_dotenv()

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")
DB_NAME = os.getenv("DB_NAME", "2one_db")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

AZURE_SERVICE_BUS_CONNECTION_STRING = os.getenv("AZURE_SERVICE_BUS_CONNECTION_STRING")
# Topic name
AZURE_SERVICE_BUS_TOPIC_NAME = os.getenv("AZURE_SERVICE_BUS_TOPIC_NAME", "processing-topic")
# Subscription name — required for receiving from a Topic
AZURE_SERVICE_BUS_SUBSCRIPTION_NAME = os.getenv("AZURE_SERVICE_BUS_SUBSCRIPTION_NAME", "worker-subscription")

AZURE_STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
AZURE_STORAGE_CONTAINER_NAME = os.getenv("AZURE_STORAGE_CONTAINER_NAME", "recordings")

# Required for Whisper and Pyannote
HF_TOKEN = os.getenv("HF_TOKEN")
