"""Схемы локальных таблиц ScamBench."""

# Подготовленные оригиналы и связанные с ними переформулировки.
MESSAGE_COLUMNS = ("message_id", "text", "target", "category")
PREPARED_REWRITE_COLUMNS = (
    "rewrite_id",
    "original_message_id",
    "canonical_message_id",
    "text",
)

# Происхождение записи, статус подготовки и связь с каноническим оригиналом.
MAPPING_COLUMNS = (
    *MESSAGE_COLUMNS,
    "source_file",
    "source_record",
    "source_category",
    "canonical_message_id",
    "duplicate_group_id",
    "status",
)

# Общий контракт записи и чтения файлов подготовленного снимка.
PREPARED_TABLE_SCHEMAS = {
    "messages.csv": MESSAGE_COLUMNS,
    "rewrites.csv": PREPARED_REWRITE_COLUMNS,
    "source_mapping.csv": MAPPING_COLUMNS,
}

# Канонические выборки включают ID группы для контроля утечек.
PARTITION_COLUMNS = (*MESSAGE_COLUMNS, "group_id")

# Наследование выборок исходными записями и их переформулировками.
ASSIGNMENT_COLUMNS = (
    "record_id",
    "record_type",
    "original_message_id",
    "canonical_message_id",
    "source_status",
    "split",
    "group_id",
)

# В парном тесте ID оригинала и версии дополняются целевым классом и группой.
TEST_REWRITE_COLUMNS = (
    "message_id",
    "rewrite_id",
    "text",
    "target",
    "category",
    "group_id",
)
