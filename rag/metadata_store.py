"""
Metadata store for fast device lookups without vector search
"""
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
import sqlite3

logger = logging.getLogger(__name__)


class MetadataStore:
    """
    Store and query device metadata without vector embeddings.
    Fast lookups for device lists, brands, etc.
    """
    
    def __init__(self, db_path: str = "./data/metadata.db"):
        """
        Initialize metadata store.
        
        Args:
            db_path: Path to SQLite database
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # Use check_same_thread=False to allow usage across threads
        # This is safe for read-heavy workloads with occasional writes
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()
    
    def _create_tables(self):
        """Create database tables."""
        cursor = self.conn.cursor()
        
        # Devices table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS devices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                brand TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT,
                full_text TEXT,
                text_length INTEGER,
                has_specs BOOLEAN,
                has_faqs BOOLEAN,
                num_sections INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(brand, title)
            )
        """)
        
        # Specifications table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS specifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id INTEGER,
                spec_key TEXT,
                spec_value TEXT,
                FOREIGN KEY (device_id) REFERENCES devices(id)
            )
        """)
        
        # FAQs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS faqs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id INTEGER,
                question TEXT,
                answer TEXT,
                FOREIGN KEY (device_id) REFERENCES devices(id)
            )
        """)
        
        # Sections table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id INTEGER,
                heading TEXT,
                content TEXT,
                section_order INTEGER,
                FOREIGN KEY (device_id) REFERENCES devices(id)
            )
        """)
        
        # Create indexes for fast lookups
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_brand ON devices(brand)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_title ON devices(title)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_brand_title ON devices(brand, title)")
        
        self.conn.commit()
        logger.info("Metadata store initialized")
    
    def add_manual(self, manual: Dict) -> int:
        """
        Add a manual to the metadata store.
        
        Args:
            manual: Manual dictionary with all fields
            
        Returns:
            Device ID
        """
        cursor = self.conn.cursor()
        
        # Insert device
        cursor.execute("""
            INSERT OR REPLACE INTO devices 
            (brand, title, url, full_text, text_length, has_specs, has_faqs, num_sections)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            manual.get('brand', ''),
            manual.get('title', ''),
            manual.get('url', ''),
            manual.get('full_text', ''),
            len(manual.get('full_text', '')),
            bool(manual.get('specifications')),
            bool(manual.get('faqs')),
            len(manual.get('sections', []))
        ))
        
        device_id = cursor.lastrowid
        
        # Insert specifications
        if manual.get('specifications'):
            for key, value in manual['specifications'].items():
                cursor.execute("""
                    INSERT INTO specifications (device_id, spec_key, spec_value)
                    VALUES (?, ?, ?)
                """, (device_id, key, value))
        
        # Insert FAQs
        if manual.get('faqs'):
            for faq in manual['faqs']:
                cursor.execute("""
                    INSERT INTO faqs (device_id, question, answer)
                    VALUES (?, ?, ?)
                """, (device_id, faq.get('question', ''), faq.get('answer', '')))
        
        # Insert sections
        if manual.get('sections'):
            for idx, section in enumerate(manual['sections']):
                cursor.execute("""
                    INSERT INTO sections (device_id, heading, content, section_order)
                    VALUES (?, ?, ?, ?)
                """, (device_id, section.get('heading', ''), section.get('content', ''), idx))
        
        self.conn.commit()
        return device_id
    
    def search_by_brand(self, brand: str) -> List[Dict]:
        """
        Search devices by brand (case-insensitive).
        
        Args:
            brand: Brand name
            
        Returns:
            List of device dictionaries
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT brand, title, url, text_length, has_specs, has_faqs, num_sections
            FROM devices
            WHERE LOWER(brand) LIKE LOWER(?)
            ORDER BY title
        """, (f'%{brand}%',))
        
        return [dict(row) for row in cursor.fetchall()]
    
    def search_by_title(self, title: str) -> List[Dict]:
        """
        Search devices by title (case-insensitive).
        
        Args:
            title: Title/model name
            
        Returns:
            List of device dictionaries
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT brand, title, url, text_length, has_specs, has_faqs, num_sections
            FROM devices
            WHERE LOWER(title) LIKE LOWER(?)
            ORDER BY brand, title
        """, (f'%{title}%',))
        
        return [dict(row) for row in cursor.fetchall()]
    
    def get_device(self, brand: str, title: str) -> Optional[Dict]:
        """
        Get a specific device by brand and title.
        
        Args:
            brand: Brand name
            title: Device title
            
        Returns:
            Device dictionary or None
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, brand, title, url, full_text, text_length, 
                   has_specs, has_faqs, num_sections
            FROM devices
            WHERE LOWER(brand) = LOWER(?) AND LOWER(title) LIKE LOWER(?)
            LIMIT 1
        """, (brand, f'%{title}%'))
        
        row = cursor.fetchone()
        return dict(row) if row else None
    
    def get_specifications(self, device_id: int) -> Dict[str, str]:
        """
        Get specifications for a device.
        
        Args:
            device_id: Device ID
            
        Returns:
            Dictionary of specifications
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT spec_key, spec_value
            FROM specifications
            WHERE device_id = ?
        """, (device_id,))
        
        return {row['spec_key']: row['spec_value'] for row in cursor.fetchall()}
    
    def get_faqs(self, device_id: int) -> List[Dict]:
        """
        Get FAQs for a device.
        
        Args:
            device_id: Device ID
            
        Returns:
            List of FAQ dictionaries
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT question, answer
            FROM faqs
            WHERE device_id = ?
        """, (device_id,))
        
        return [dict(row) for row in cursor.fetchall()]
    
    def get_sections(self, device_id: int) -> List[Dict]:
        """
        Get sections for a device.
        
        Args:
            device_id: Device ID
            
        Returns:
            List of section dictionaries
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT heading, content
            FROM sections
            WHERE device_id = ?
            ORDER BY section_order
        """, (device_id,))
        
        return [dict(row) for row in cursor.fetchall()]
    
    def get_all_brands(self) -> List[str]:
        """Get list of all unique brands."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT DISTINCT brand
            FROM devices
            ORDER BY brand
        """)
        return [row['brand'] for row in cursor.fetchall()]
    
    def get_stats(self) -> Dict:
        """Get metadata store statistics."""
        cursor = self.conn.cursor()
        
        cursor.execute("SELECT COUNT(*) as count FROM devices")
        device_count = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(DISTINCT brand) as count FROM devices")
        brand_count = cursor.fetchone()['count']
        
        cursor.execute("SELECT COUNT(*) as count FROM sections")
        section_count = cursor.fetchone()['count']
        
        return {
            'total_devices': device_count,
            'total_brands': brand_count,
            'total_sections': section_count,
            'database_path': str(self.db_path)
        }
    
    def close(self):
        """Close database connection."""
        self.conn.close()

