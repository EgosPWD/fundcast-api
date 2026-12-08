# Diagrama entidad-relación

Generado a partir de las migraciones de `alembic/versions/` (0001 a 0003). GitHub renderiza el bloque mermaid.

`funding_rounds` es la única tabla de rondas: guarda las filas cargadas desde CSV y las predicciones. Tiene dos resultados: `predicted_amount_usd` (lo que generó la IA, vacío en filas de CSV) y `amount_usd` (el valor real, del archivo o llenado a mano). Guarda las columnas del CSV **sin `news_excerpt`**: esa columna contiene el monto escrito (fuga de datos) y nunca se almacena.

```mermaid
erDiagram
    users |o--o{ funding_rounds : "predice / valida"
    users ||--o{ training_files : "sube"
    model_versions |o--o{ funding_rounds : "predice"
    training_files |o--o{ model_versions : "última carga incluida"
    training_files |o--o{ funding_rounds : "carga"

    users {
        int id PK
        varchar email UK
        varchar password_hash "bcrypt"
        varchar role "user | admin"
        timestamptz created_at
    }
    training_files {
        int id PK
        varchar filename
        varchar stored_path
        int rows "filas recibidas"
        int rows_inserted "filas nuevas guardadas"
        int rows_duplicated "ya existían o se repetían en el archivo"
        int rows_rejected "filas inválidas"
        int uploaded_by FK
        varchar status "loaded | failed"
        timestamptz created_at
    }
    funding_rounds {
        int id PK
        varchar round_id UK "nullable; repetidos se ignoran"
        date announced_date
        int year
        varchar company_name
        varchar company_domain "clave del historial"
        varchar country
        varchar city
        varchar sector
        int founded_year
        varchar stage
        float amount_usd "resultado real; null hasta validar una predicción"
        varchar amount_status "pending en predicciones sin validar"
        varchar lead_investor
        int investor_count
        int news_mentions
        varchar news_source
        varchar news_url
        varchar fliar_profile_url
        int training_file_id FK "archivo que trajo la fila"
        varchar row_hash UK "hash_fila: SHA-256 del contenido; null en predicciones"
        varchar origin "upload | prediction"
        float predicted_amount_usd "resultado de la IA; null en filas de CSV"
        float predicted_log10
        int user_id FK "quien pidió la predicción"
        int model_version_id FK "versión que predijo"
        jsonb prediction_input "cuerpo enviado a POST /predict"
        int validated_by FK "quien llenó el monto real"
        timestamptz validated_at
        timestamptz created_at
    }
    model_versions {
        int id PK
        int version UK
        varchar artifact_path
        bool is_active "a lo sumo una activa (índice único parcial)"
        float mae_log
        float r2
        float rmse_log
        float mdape
        float coverage
        int n_train
        int n_test
        jsonb params
        int training_file_id FK "última carga incluida; null para la v1"
        timestamptz created_at
    }
```
