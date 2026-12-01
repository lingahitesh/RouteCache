"""
Migration 002: Fix naive timestamps in cache_entries

Purpose: Convert naive ISO timestamps to UTC-aware format.
         Prevents TypeError when comparing aware with naive datetimes.

Context: Fix 2.7 - Old rows have naive timestamps, new code expects aware.

Usage:
    python app/db/migrations/002_fix_naive_timestamps.py
"""

import shutil
from pathlib import Path
from datetime import datetime
from app.db.connection import get_db
from config.config import load_config


def migrate():
    """Fix naive timestamps in cache_entries table."""
    config = load_config()
    db_path = Path(config.logging.db_path)
    
    if not db_path.exists():
        print(f"Database not found at {db_path}")
        return
    
    # Backup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = db_path.parent / f"{db_path.stem}_backup_{timestamp}{db_path.suffix}"
    shutil.copy2(db_path, backup_path)
    print(f"✓ Backup: {backup_path}")
    
    conn = get_db()
    cursor = conn.cursor()
    
    try:
        # Find rows with naive timestamps (no 'Z' or timezone offset)
        cursor.execute("""
            SELECT id, created_at, last_accessed_at, ttl_expires_at
            FROM cache_entries
            WHERE created_at NOT LIKE '%+%' AND created_at NOT LIKE '%Z'
        """)
        rows = cursor.fetchall()
        
        if not rows:
            print("✓ No naive timestamps found")
            return
        
        print(f"Fixing {len(rows)} rows with naive timestamps...")
        
        for row_id, created, accessed, expires in rows:
            # Add 'Z' suffix to indicate UTC
            new_created = created + 'Z' if created and 'Z' not in created else created
            new_accessed = accessed + 'Z' if accessed and 'Z' not in accessed else accessed
            new_expires = expires + 'Z' if expires and 'Z' not in expires else expires
            
            cursor.execute("""
                UPDATE cache_entries
                SET created_at = ?, last_accessed_at = ?, ttl_expires_at = ?
                WHERE id = ?
            """, (new_created, new_accessed, new_expires, row_id))
        
        conn.commit()
        print(f"✓ Fixed {len(rows)} timestamps")
        print(f"✓ Backup: {backup_path}")
        
    except Exception as e:
        conn.rollback()
        print(f"✗ Migration failed: {e}")
        raise


if __name__ == "__main__":
    migrate()