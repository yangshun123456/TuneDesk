CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    repo_id TEXT,
    local_path TEXT NOT NULL UNIQUE,
    model_type TEXT,
    quant_bits INTEGER,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    parent_dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
    dir_path TEXT NOT NULL,
    format_type TEXT NOT NULL,
    train_count INTEGER NOT NULL DEFAULT 0,
    valid_count INTEGER NOT NULL DEFAULT 0,
    test_count INTEGER NOT NULL DEFAULT 0,
    pending_count INTEGER NOT NULL DEFAULT 0,
    token_stats_json TEXT,
    status TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS training_runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    parent_run_id TEXT REFERENCES training_runs(id) ON DELETE SET NULL,
    parent_checkpoint TEXT,
    base_model_id TEXT REFERENCES models(id) ON DELETE SET NULL,
    dataset_id TEXT REFERENCES datasets(id) ON DELETE SET NULL,
    adapter_dir TEXT NOT NULL,
    config_yaml TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    best_val_loss REAL,
    final_train_loss REAL,
    started_at INTEGER NOT NULL,
    finished_at INTEGER,
    error_summary TEXT
);

CREATE TABLE IF NOT EXISTS training_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES training_runs(id) ON DELETE CASCADE,
    step INTEGER NOT NULL,
    split TEXT NOT NULL,
    loss REAL NOT NULL,
    lr REAL,
    it_per_sec REAL,
    tok_per_sec REAL,
    peak_mem_gb REAL,
    ts INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_metrics_run_step
    ON training_metrics(run_id, step);

CREATE TABLE IF NOT EXISTS adapters (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    run_id TEXT REFERENCES training_runs(id) ON DELETE SET NULL,
    base_model_id TEXT REFERENCES models(id) ON DELETE SET NULL,
    adapter_path TEXT NOT NULL UNIQUE,
    best_checkpoint TEXT,
    notes TEXT,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS export_jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    source_model_id TEXT,
    adapter_id TEXT,
    checkpoint TEXT,
    target_format TEXT,
    output_path TEXT,
    status TEXT NOT NULL,
    error_summary TEXT,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    system_prompt TEXT,
    model_label TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    reasoning TEXT,
    ttft_ms INTEGER,
    tok_per_sec REAL,
    model_label TEXT,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
    ON chat_messages(session_id, created_at);
