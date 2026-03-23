from azure.servicebus import ServiceBusClient, ServiceBusReceiver
from azure.storage.blob import BlobServiceClient
from src.config import (
    AZURE_SERVICE_BUS_CONNECTION_STRING,
    AZURE_SERVICE_BUS_TOPIC_NAME,
    AZURE_SERVICE_BUS_SUBSCRIPTION_NAME,
    AZURE_STORAGE_CONNECTION_STRING,
    AZURE_STORAGE_CONTAINER_NAME,
)
import urllib.parse
import os
import logging

def download_blob_to_local(blob_url: str, local_path: str):
    """
    Parses blob URL to extract filename, and downloads from Azure Blob Storage to a local path.
    """
    try:
        parsed_url = urllib.parse.urlparse(blob_url)
        # Blob name is the path without the container name
        path_parts = parsed_url.path.strip("/").split("/")
        # Path parts: ['container_name', 'user_id', 'filename.wav']
        if len(path_parts) > 1 and path_parts[0] == AZURE_STORAGE_CONTAINER_NAME:
            blob_name = "/".join(path_parts[1:])
        else:
            blob_name = "/".join(path_parts) # Fallback

        blob_service_client = BlobServiceClient.from_connection_string(AZURE_STORAGE_CONNECTION_STRING)
        blob_client = blob_service_client.get_blob_client(
            container=AZURE_STORAGE_CONTAINER_NAME, blob=blob_name
        )

        with open(local_path, "wb") as f:
            download_stream = blob_client.download_blob()
            f.write(download_stream.readall())
        
        return True
    except Exception as e:
        logging.error(f"Error downloading blob: {e}")
        return False

def get_service_bus_receiver() -> ServiceBusReceiver:
    """
    Creates a receiver for the Azure Service Bus Topic + Subscription.
    Topics require a subscription name (unlike queues which are point-to-point).
    """
    try:
        client = ServiceBusClient.from_connection_string(AZURE_SERVICE_BUS_CONNECTION_STRING)
        # Use get_subscription_receiver for Topics (instead of get_queue_receiver)
        receiver = client.get_subscription_receiver(
            topic_name=AZURE_SERVICE_BUS_TOPIC_NAME,
            subscription_name=AZURE_SERVICE_BUS_SUBSCRIPTION_NAME,
        )
        logging.info(f"Connected to Service Bus Topic '{AZURE_SERVICE_BUS_TOPIC_NAME}' "
                     f"subscription '{AZURE_SERVICE_BUS_SUBSCRIPTION_NAME}'")
        return receiver
    except Exception as e:
        logging.error(f"Error connecting to Service Bus Topic: {e}")
        raise
