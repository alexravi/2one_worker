import os
import json
import hashlib
import librosa
import numpy as np
import subprocess
import logging
from typing import Optional, List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity
# Assuming qdrant_client might be used for Layer 3. 
# We'll put a placeholder/interface for it.
# from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)

class AudioDuplicateDetector:
    def __init__(self, db_session=None, qdrant_client=None):
        self.db = db_session
        self.qdrant = qdrant_client
        
    def _normalize_audio(self, input_path: str) -> Optional[str]:
        """
        Step 0: Normalize audio to 16kHz mono using ffmpeg.
        Returns the path to the normalized audio file, or None if it fails.
        """
        output_path = f"{input_path}_normalized.wav"
        try:
            # ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
            cmd = ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", output_path]
            # Use capture_output to prevent flooding console, but we might want to log errors
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                logger.error(f"FFmpeg normalization failed: {result.stderr}")
                return None
            return output_path
        except Exception as e:
            logger.error(f"Error normalizing audio: {e}")
            return None

    def _get_hash(self, file_path: str) -> str:
        """
        Step 1: Compute SHA-256 hash
        """
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def _hash_check(self, file_hash: str) -> Optional[str]:
        """
        Layer 1: Lookup hash in DB
        Replace with actual DB lookup.
        """
        # Example:
        # result = self.db.query(Recording).filter(Recording.file_hash == file_hash).first()
        # if result: return result.id
        return None  # Change to return DB ID if matched

    def _metadata_pre_filter(self, phone: str, duration: float, size: int) -> List[str]:
        """
        Layer 2: Filter by phone, duration (±2s), file_size (±5%)
        Returns a list of candidate IDs.
        """
        # Example SQL equivalent:
        # SELECT id FROM recordings 
        # WHERE phone_number = phone
        # AND duration BETWEEN duration - 2 AND duration + 2
        # AND file_size BETWEEN size * 0.95 AND size * 1.05
        # return [rec.id for rec in results]
        return []

    def _get_embedding(self, file_path: str) -> List[float]:
        """
        Generate embedding for the audio.
        This would be used for ANN search.
        """
        # For this pipeline, you might use pyannote.audio embeddings or similar.
        # This is a placeholder for wherever the main embedding logic runs.
        # Since the user requested "ANN search query_vector=new_embedding", we assume we generate it here or pass it in.
        return [0.0] * 512 # Placeholder dummy embedding

    def _ann_vector_search(self, embedding: List[float], candidate_ids: List[str]) -> List[dict]:
        """
        Layer 3: ANN Search limited to the remaining candidates.
        """
        # You'd filter the ANN search by the candidate_ids retrieved from Layer 2.
        # Example Qdrant pseudo-code:
        # results = self.qdrant.search(
        #     collection_name="recordings",
        #     query_vector=embedding,
        #     query_filter=models.Filter(
        #         must=[models.FieldCondition(key="id", match=models.MatchAny(any=candidate_ids))]
        #     ),
        #     limit=10,
        #     score_threshold=0.75
        # )
        # return [{"id": r.id, "score": r.score} for r in results]
        return [] # Placeholder

    def _get_fingerprint(self, file_path: str) -> Optional[dict]:
        """
        Step 4c: Chromaprint fingerprint
        """
        try:
            result = subprocess.run(
                ["fpcalc", "-json", file_path],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                return json.loads(result.stdout)
            else:
                logger.error(f"fpcalc failed: {result.stderr}")
                return None
        except Exception as e:
            logger.error(f"Error generating fingerprint: {e}")
            return None
            
    def _extract_mfcc(self, file_path: str) -> np.ndarray:
        """
        Step 4a: Extract MFCC
        """
        y, sr = librosa.load(file_path, sr=16000, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        return np.mean(mfcc, axis=1)

    def _compare_mfcc(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Step 4b: Cosine similarity
        """
        score = cosine_similarity([vec1], [vec2])[0][0]
        return float(score)

    def _format_result(
        self,
        status: str,
        confidence: float,
        matched_id: Optional[str],
        algorithm: str,
        score: float,
        reason: str
    ) -> Dict[str, Any]:
        """
        Format the final output exactly as requested
        """
        return {
            "status": status,
            "confidence": round(confidence, 4),
            "matched_recording_id": matched_id,
            "algorithm_used": algorithm,
            "similarity_score": round(score, 4),
            "reason": reason
        }

    def detect_duplicate(
        self, 
        input_file_path: str,
        phone_number: str,
        duration: float,
        file_size: int,
        get_existing_mfcc_fn=None,
        get_existing_fp_fn=None
    ) -> Dict[str, Any]:
        """
        Main pipeline execution.
        get_existing_mfcc_fn(id) -> np.ndarray
        get_existing_fp_fn(id) -> dict
        These helper functions would retrieve data from the DB to compare against without rescanning the DB audio files.
        """
        norm_path = self._normalize_audio(input_file_path)
        if not norm_path:
            return self._format_result("UNIQUE", 1.0, None, "none", 0.0, "Normalization failed, assumed unique")
            
        try:
            # LAYER 1: Hash Check
            file_hash = self._get_hash(norm_path)
            exact_match_id = self._hash_check(file_hash)
            
            if exact_match_id:
                return self._format_result(
                    "EXACT_DUPLICATE", 1.0, exact_match_id, "hash", 1.0, 
                    "SHA-256 hash matched exactly in DB"
                )
                
            # LAYER 2: Metadata Pre-filter
            candidates_layer2 = self._metadata_pre_filter(phone_number, duration, file_size)
            if not candidates_layer2:
                return self._format_result("UNIQUE", 1.0, None, "metadata", 0.0, "No candidates passed metadata pre-filter")
                
            # LAYER 3: ANN Vector Search
            new_embedding = self._get_embedding(norm_path)
            candidates_layer3 = self._ann_vector_search(new_embedding, candidates_layer2)
            if not candidates_layer3:
                return self._format_result("UNIQUE", 1.0, None, "ann_search", 0.0, "No candidates passed ANN vector search above 0.75 threshold")
                
            # Process remaining 5-10 candidates
            # We assume candidates_layer3 is a list of dicts: [{"id": id, "score": ann_score}]
            # We want to find the BEST match among them using Layer 4.
            
            # LAYER 4: Precise Similarity Check
            new_fp = self._get_fingerprint(norm_path)
            new_mfcc = self._extract_mfcc(norm_path)
            
            best_match_id = None
            best_status = "UNIQUE"
            best_algorithm = "none"
            best_reason = "No match"
            highest_confidence = 0.0
            highest_score = 0.0
            
            for candidate in candidates_layer3:
                cand_id = candidate["id"]
                
                # Check fingerprint match first (requires external db lookup hook)
                if get_existing_fp_fn and new_fp:
                    existing_fp = get_existing_fp_fn(cand_id)
                    if existing_fp:
                        # Simplified fingerprint comparison logic
                        # In reality you would compare the Chromaprint values
                        if new_fp.get("fingerprint") == existing_fp.get("fingerprint"):
                            return self._format_result(
                                "NEAR_DUPLICATE", 0.95, cand_id, "fingerprint", 1.0, 
                                "Chromaprint fingerprint exact match"
                            )
                
                # If no FP match or no fn provided, use MFCC
                if get_existing_mfcc_fn:
                    existing_mfcc = get_existing_mfcc_fn(cand_id)
                    if existing_mfcc is not None:
                        sim_score = self._compare_mfcc(new_mfcc, existing_mfcc)
                        
                        if sim_score >= 0.92:
                            # We found a definitive near duplicate
                            return self._format_result(
                                "NEAR_DUPLICATE", sim_score, cand_id, "mfcc", sim_score, 
                                "MFCC cosine similarity >= 0.92"
                            )
                        elif sim_score >= 0.75:
                            # It's suspicious, keep track if it's the highest so far
                            if sim_score > highest_score:
                                best_status = "SUSPICIOUS"
                                best_match_id = cand_id
                                best_algorithm = "mfcc"
                                highest_confidence = sim_score
                                highest_score = sim_score
                                best_reason = "MFCC cosine similarity 0.75 - 0.91"
            
            # If we went through all candidates and only found suspicious, return the highest suspicious
            if best_status == "SUSPICIOUS":
                return self._format_result(
                    best_status, highest_confidence, best_match_id, best_algorithm, highest_score, best_reason
                )

            # If we got here, no candidates matched >= 0.75 in precise checks
            return self._format_result("UNIQUE", 1.0, None, "combined", 0.0, "Candidates evaluated but none reached match thresholds")

        finally:
            # Cleanup temporary normalized file
            if os.path.exists(norm_path):
                os.remove(norm_path)
