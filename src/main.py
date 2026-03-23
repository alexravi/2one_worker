import logging
import json
import os
import time
from src.azure_services import get_service_bus_receiver, download_blob_to_local
from src.processor import process_audio
from src.database import update_recording_status

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def process_message(msg):
    try:
        body = b"".join(msg.body).decode("utf-8")
        event = json.loads(body)
        
        recording_id = event.get("recordingId")
        blob_url = event.get("blobUrl")

        if not recording_id or not blob_url:
            logging.error("Invalid event message missing IDs")
            return

        logging.info(f"Processing recording: {recording_id}")

        local_path = f"/tmp/{recording_id}.wav"
        
        # 1. Download
        success = download_blob_to_local(blob_url, local_path)
        if not success:
            update_recording_status(recording_id, {"validation_status": "rejected"})
            return

        # 2. Extract Metadata via AI Services
        metadata = process_audio(local_path)
        
        # 3. Update DB (includes wallet funding if approved)
        update_recording_status(recording_id, metadata)
        
        # Cleanup
        if os.path.exists(local_path):
            os.remove(local_path)

        logging.info(f"Successfully processed {recording_id}")
    except Exception as e:
        logging.error(f"Error processing message: {e}")

def main():
    logging.info("Starting Worker Service loop...")
    
    while True:
        try:
            receiver = get_service_bus_receiver()
            with receiver:
                logging.info("Listening for messages on Service Bus...")
                for msg in receiver:
                    process_message(msg)
                    receiver.complete_message(msg)
        except Exception as e:
            logging.error(f"Service Bus receiver error: {e}. Retrying in 10 seconds...")
            time.sleep(10)

if __name__ == "__main__":
    main()
