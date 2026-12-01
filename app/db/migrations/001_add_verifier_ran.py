"""
Migration 001: Add verifier_ran column to request_logs

Purpose: Track whether the verifier was actually invoked for a request,
         separate from the verifier_verdict (which can be NULL if verifier
         was not run OR if it failed to execute).

Context: Fix 1.2 corrects cache_status labeling. This migration adds
         an explicit boolean to audit verification execution.

Usage:
    python app/db/migrations/001_add_verifier_ran.py
"""

import shutil
from pathlib import Path
from datetime import datetime
from app.db.connection import get_db
from config.config import load_config


def migrate():
    """Add verifier_ran column to request_logs table."""
    config = load_config()
    db_path = Path(config.logging.db_path)
    
    if not db_path.exists():
        print(f"Database not found at {db_path}")
        print("Nothing to migrate.")
        return
    
    # Create backup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = db_path.parent / f"{db_path.stem}_backup_{timestamp}{db_path.suffix}"
    shutil.copy2(db_path, backup_path)
    print(f"✓ Backup created: {backup_path}")
    
    # Get connection via existing infrastructure
    conn = get_db()
    cursor = conn.cursor()
    
    try:
        # Check if column already exists
        cursor.execute("PRAGMA table_info(request_logs)")
        columns = [row[1] for row in cursor.fetchall()]
        
        if "verifier_ran" in columns:
            print("✓ Column '\''verifier_ran'\'' already exists. Skipping migration.")
            return
        
        print("Adding '\''verifier_ran'\'' column to request_logs...")
        
        # Add the column (defaults to FALSE for new rows)
        cursor.execute("""
            ALTER TABLE request_logs 
            ADD COLUMN verifier_ran BOOLEAN NOT NULL DEFAULT 0
        """)
        
        # Backfill existing rows: if verifier_verdict is not NULL, verifier ran
        cursor.execute("""
            UPDATE request_logs 
            SET verifier_ran = 1 
            WHERE verifier_verdict IS NOT NULL
        """)
        
        rows_updated = cursor.rowcount
        conn.commit()
        
        print(f"✓ Column added successfully")
        print(f"✓ Backfilled {rows_updated} existing rows")
        
        # Verify
        cursor.execute("SELECT COUNT(*) FROM request_logs WHERE verifier_ran = 1")
        verified_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM request_logs")
        total_count = cursor.fetchone()[0]
        
        print(f"✓ Migration complete:")
        print(f"  - Total requests: {total_count}")
        print(f"  - Verifier ran: {verified_count}")
        print(f"  - Backup: {backup_path}")
        
    except Exception as e:
        conn.rollback()
        print(f"✗ Migration failed: {e}")
        print(f"Database unchanged. Backup available at: {backup_path}")
        raise


if __name__ == "__main__":
    migrate()