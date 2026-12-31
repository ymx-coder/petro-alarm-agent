-- 运行时只读账号。由 PostgreSQL 镜像在空卷首次初始化时于 init.sql 后运行；
-- 本脚本幂等，可在已有库上手动重跑以同步密码与授权（84）。
-- 注意：仅改 Compose 的 READER_PASSWORD 环境变量不会改已有卷内密码，
-- 需重跑本脚本或手动 ALTER ROLE alarm_reader PASSWORD '...';（见 docker-compose.yml 头注释）。
\getenv reader_password READER_PASSWORD
-- psql 变量在 DO 的 dollar-quoted 块内不做替换，先存入会话配置再读取。
SELECT set_config('app.reader_password', :'reader_password', false);
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'alarm_reader') THEN
        EXECUTE format(
            'ALTER ROLE alarm_reader LOGIN PASSWORD %L',
            current_setting('app.reader_password')
        );
    ELSE
        EXECUTE format(
            'CREATE ROLE alarm_reader LOGIN PASSWORD %L',
            current_setting('app.reader_password')
        );
    END IF;
END
$$;
GRANT USAGE ON SCHEMA public TO alarm_reader;
GRANT SELECT ON devices, device_aliases, alarms, sop_documents TO alarm_reader;
ALTER ROLE alarm_reader SET default_transaction_read_only = on;
ALTER ROLE alarm_reader SET statement_timeout = '5s';
ALTER ROLE alarm_reader CONNECTION LIMIT 10;
