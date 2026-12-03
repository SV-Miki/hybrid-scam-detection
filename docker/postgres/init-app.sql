-- Приложение и миграции используют владельца базы без прав суперпользователя.
\getenv app_user SCAM_DB_USER
\getenv app_password SCAM_DB_PASSWORD
\getenv db_name POSTGRES_DB
CREATE ROLE :"app_user" LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'app_password';
ALTER DATABASE :"db_name" OWNER TO :"app_user";
