import librosa
import whisper
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
import torch
import logging
from src.config import HF_TOKEN

# Initialize models globally to keep them in memory
# Only loading whisper if actually doing transcription to save memory. We mostly need language detection.
logging.info("Loading Whisper model...")
try:
    whisper_model = whisper.load_model("base")
except Exception as e:
    logging.error(f"Whisper failed to load: {e}")
    whisper_model = None

logging.info("Loading Pyannote Diarization pipeline...")
try:
    diarization_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HF_TOKEN
    )
    if torch.cuda.is_available():
        diarization_pipeline.to(torch.device("cuda"))
except Exception as e:
    logging.error(f"Pyannote failed to load (Ensure HF_TOKEN is valid): {e}")
    diarization_pipeline = None

def process_audio(file_path: str):
    """
    Extracts metadata from the audio file using Librosa, Pyannote, and Whisper.
    Returns: dict with duration, sample_rate, language, speaker_count, validation_status
    """
    try:
        # 1. Base Metadata using Librosa
        y, sr = librosa.load(file_path, sr=None) # Preserve original sample rate
        duration = librosa.get_duration(y=y, sr=sr)
        
        # 2. Language Detection using Whisper
        language = "unknown"
        if whisper_model:
            # load audio and pad/trim it to fit 30 seconds
            audio = whisper.load_audio(file_path)
            audio = whisper.pad_or_trim(audio)
            # make log-Mel spectrogram and move to the same device as the model
            mel = whisper.log_mel_spectrogram(audio, n_mels=whisper_model.dims.n_mels).to(whisper_model.device)
            # detect the spoken language
            _, probs = whisper_model.detect_language(mel)
            language = max(probs, key=probs.get)

        # 3. Speaker Count using Pyannote Diarization
        speaker_count = 1 # Default assumption
        if diarization_pipeline:
            # We use a progress hook (optional) to track Pyannote process
            with ProgressHook() as hook:
                diarization = diarization_pipeline(file_path, hook=hook)
            
            # Count unique speakers in the diarization annotation
            speakers = set()
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                speakers.add(speaker)
            
            speaker_count = len(speakers) if len(speakers) > 0 else 1

        # Validation Logic
        # E.g. Require audio > 5 seconds, sample_rate >= 16000
        validation_status = 'approved'
        if duration < 5.0 or sr < 8000:
            validation_status = 'rejected'

        return {
            "duration": float(duration),
            "sample_rate": int(sr),
            "language": language,
            "speaker_count": int(speaker_count),
            "validation_status": validation_status
        }
    except Exception as e:
        logging.error(f"Error processing audio metadata: {e}")
        return {
            "validation_status": "rejected"
        }
