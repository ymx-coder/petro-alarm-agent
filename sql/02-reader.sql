-- 仅供 Compose 新建演示库使用，由 PostgreSQL 镜像内的 psql 在 init.sql 后运行。
-- 管理账号只负责装载样例。运行时账号仅能读取四张业务表。
\getenv reader_password READER_PASSWORD
CREATE ROLE alarm_reader LOGIN PASSWORD :'reader_password';
GRANT USAGE ON SCHEMA public TO alarm_reader;
GRANT SELECT ON devices, device_aliases, alarms, sop_documents TO alarm_reader;
ALTER ROLE alarm_reader SET default_transaction_read_only = on;
