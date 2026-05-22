import sqlite3
import json
import os
from datetime import date

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attendance.db')


def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            face_encoding TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            date DATE NOT NULL,
            marked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (person_id) REFERENCES persons(id),
            UNIQUE(person_id, date)
        )
    ''')
    conn.commit()
    conn.close()


def add_person(name, encoding):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'INSERT INTO persons (name, face_encoding) VALUES (?, ?)',
        (name, json.dumps(encoding.tolist()))
    )
    conn.commit()
    pid = c.lastrowid
    conn.close()
    return pid


def get_all_persons():
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT id, name, face_encoding FROM persons')
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


def delete_person(person_id):
    conn = get_connection()
    c = conn.cursor()
    c.execute('DELETE FROM attendance WHERE person_id = ?', (person_id,))
    c.execute('DELETE FROM persons WHERE id = ?', (person_id,))
    conn.commit()
    conn.close()


def mark_attendance(person_id):
    today = date.today().isoformat()
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'INSERT OR IGNORE INTO attendance (person_id, date) VALUES (?, ?)',
        (person_id, today)
    )
    conn.commit()
    affected = c.rowcount > 0
    conn.close()
    return affected


def is_present_today(person_id):
    today = date.today().isoformat()
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        'SELECT id FROM attendance WHERE person_id = ? AND date = ?',
        (person_id, today)
    )
    row = c.fetchone()
    conn.close()
    return row is not None


def get_today_attendance():
    today = date.today().isoformat()
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        SELECT p.name, a.marked_at
        FROM attendance a
        JOIN persons p ON a.person_id = p.id
        WHERE a.date = ?
        ORDER BY a.marked_at
    ''', (today,))
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


def get_all_attendance():
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        SELECT p.name, a.date, a.marked_at
        FROM attendance a
        JOIN persons p ON a.person_id = p.id
        ORDER BY a.date DESC, a.marked_at DESC
    ''')
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


def get_persons_count():
    conn = get_connection()
    c = conn.cursor()
    c.execute('SELECT COUNT(*) as cnt FROM persons')
    cnt = c.fetchone()['cnt']
    conn.close()
    return cnt
