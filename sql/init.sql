-- 石化园区防爆巡检机器人告警辅助排查 Agent 数据库初始化脚本
-- 依赖 PostgreSQL 16 + pg_trgm + pgvector

CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS devices (
    device_id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    short_name VARCHAR(64) NOT NULL,
    device_type VARCHAR(64) NOT NULL,
    zone VARCHAR(32) NOT NULL,
    location VARCHAR(128) NOT NULL,
    explosion_proof_grade VARCHAR(32) NOT NULL,
    status VARCHAR(32) NOT NULL,
    latest_metrics JSONB NOT NULL,
    full_ledger_metadata JSONB NOT NULL,
    last_reported_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS device_aliases (
    id SERIAL PRIMARY KEY,
    device_id VARCHAR(64) NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
    alias VARCHAR(128) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_devices_name_trgm ON devices USING gin (name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_devices_short_name_trgm ON devices USING gin (short_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_device_aliases_trgm ON device_aliases USING gin (alias gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_devices_zone ON devices(zone);

CREATE TABLE IF NOT EXISTS alarms (
    alarm_id VARCHAR(64) PRIMARY KEY,
    device_id VARCHAR(64) NOT NULL REFERENCES devices(device_id) ON DELETE CASCADE,
    zone VARCHAR(32) NOT NULL,
    fault_code VARCHAR(64) NOT NULL,
    severity VARCHAR(16) NOT NULL,
    title VARCHAR(160) NOT NULL,
    description TEXT NOT NULL,
    sensor_payload JSONB NOT NULL,
    triggered_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_alarms_device_time ON alarms(device_id, triggered_at DESC);
CREATE INDEX IF NOT EXISTS idx_alarms_fault_code ON alarms(fault_code);

CREATE TABLE IF NOT EXISTS sop_documents (
    doc_id VARCHAR(64) PRIMARY KEY,
    title VARCHAR(200) NOT NULL,
    section VARCHAR(128) NOT NULL,
    device_type VARCHAR(64) NOT NULL,
    fault_codes TEXT[] NOT NULL,
    keywords TEXT[] NOT NULL,
    content TEXT NOT NULL,
    citation VARCHAR(256) NOT NULL,
    -- 同一库仅使用一种向量模型。空库可选择离线 128 维或其他模型的原生维度。
    embedding vector NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sop_fault_codes ON sop_documents USING gin (fault_codes);
-- 小语料采用精确余弦查询，并以 doc_id 打破平分。扩容后可按模型维度单独建近似索引。
