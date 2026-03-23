from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from src.config import DATABASE_URL
import logging

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def update_recording_status(recording_id: str, updates: dict):
    db = SessionLocal()
    try:
        set_clause = ", ".join([f"{k} = :{k}" for k in updates.keys()])
        query = text(f"UPDATE recordings SET {set_clause} WHERE id = :recording_id")
        updates["recording_id"] = recording_id
        db.execute(query, updates)
        
        # Check if we need to credit wallet (basic demo logic)
        if updates.get('validation_status') == 'approved':
            credit_wallet(db, recording_id)
            
        db.commit()
    except Exception as e:
        db.rollback()
        logging.error(f"Error updating recording {recording_id}: {e}")
    finally:
        db.close()

def credit_wallet(db, recording_id: str):
    """
    Finds the user via recording, adds to wallet balance and adds transaction
    """
    # Simplified logic for pure SQL implementation
    query_user = text("SELECT user_id FROM recordings WHERE id = :rec_id")
    res = db.execute(query_user, {"rec_id": recording_id}).fetchone()
    if not res: return
    
    user_id = res[0]
    payout_rate = 0.50 # fixed test rate
    
    query_wallet = text("UPDATE wallets SET balance = balance + :amt WHERE user_id = :uid")
    db.execute(query_wallet, {"amt": payout_rate, "uid": user_id})
    
    # Needs uuid for ID
    query_tx = text('''
        INSERT INTO transactions (id, user_id, recording_id, amount, status, created_at) 
        VALUES (gen_random_uuid(), :uid, :rec_id, :amt, 'completed', NOW())
    ''')
    db.execute(query_tx, {"uid": user_id, "rec_id": recording_id, "amt": payout_rate})
