# Startup Funding API

API REST que estima el monto en USD de una ronda de financiación de una startup.
Trabajo final de la materia de IA. El cliente web vive en otro repositorio; este solo expone la API.

- **Modelo:** `HistGradientBoostingRegressor` dentro de un `Pipeline` de scikit-learn, entrenado sobre `log10(amount_usd)` con 14 variables. Viene del notebook `notebooks/Startups_Monto_CRISP_ML.ipynb`.
- **Métricas en test (3.190 filas):** R² 0,615 · MAE_log 0,350 · RMSE_log 0,495 · MdAPE 52,9 % · cobertura ±50 % del 47,3 %.
- **Datos:** dataset de Kaggle [`fliarbi/global-startup-funding-rounds-2019-2026`](https://www.kaggle.com/datasets/fliarbi/global-startup-funding-rounds-2019-2026), archivo `global_startup_funding_sample.csv` (20.227 filas). Licencia **CC BY-NC**, solo para uso académico. Por eso el CSV **no** está en el repositorio.

## Qué hace la API

| Requisito | Endpoint | Rol |
|---|---|---|
| Enviar datos al modelo y obtener la predicción | `POST /predict` | user, admin |
| Historial de predicciones: datos enviados, resultado de la IA y resultado real | `GET /predictions?page=1&size=20` | user (solo las suyas), admin (todas) |
| Llenar a mano el monto real de una predicción | `PATCH /predictions/{id}/actual` | user (solo las suyas), admin (todas) |
| Métricas de rendimiento del modelo | `GET /metrics` | user, admin |
| Reentrenar el modelo con información actualizada | `POST /retrain` | admin |
| Enviar el archivo de entrenamiento (CSV) | `POST /training-files` | admin |
| Vocabulario del modelo activo para el formulario (etapas, sectores, países, ciudades por país, inversores líderes, fuentes de prensa) | `GET /options` | user, admin |
| Registro e inicio de sesión (JWT) | `POST /auth/register`, `POST /auth/login` | público |
| Estado del servicio | `GET /health` | público |

El contrato completo está en [`docs/openapi.json`](docs/openapi.json). Con la API corriendo, también se puede ver y probar en `/docs` (Swagger).

**Errores:** siempre en JSON con la forma `{"detail": "..."}`.

| Código | Cuándo |
|---|---|
| 401 | sin token o con un token inválido |
| 403 | el rol no tiene permiso |
| 409 | email ya registrado, o ya hay un reentrenamiento en curso |
| 422 | entrada inválida, CSV inválido o datos insuficientes para la partición estratificada |
| 503 | no hay un modelo activo |

## Puesta en marcha con Docker (recomendada)

Requisitos: Docker con Compose v2.

1. Copia el CSV de Kaggle en `data/global_startup_funding_sample.csv`.
2. Crea el `.env` a partir del ejemplo y cambia los secretos:
   ```bash
   cp .env.example .env
   # DB_PASSWORD, JWT_SECRET (al menos 32 caracteres: openssl rand -hex 32) y ADMIN_PASSWORD
   ```
3. Levanta la base de datos y la API:
   ```bash
   docker compose up -d --build
   ```
4. Abre <http://localhost:8000/docs>. Si el puerto 8000 está ocupado, usa `API_PORT=8001 docker compose up -d`.

**Qué pasa en el primer arranque:**
1. Se aplican las migraciones de Alembic.
2. Se crea el admin del `.env`, si no existe.

La base de datos **empieza vacía**: no se carga ningún CSV ni se registra ningún modelo. El flujo es:
1. `POST /training-files`: un admin sube un CSV y sus filas se guardan en `funding_rounds`.
2. `POST /retrain`: entrena leyendo **solo de la base de datos** y crea la **versión 1**, que queda activa.
3. Desde ahí `POST /predict` y `GET /options` responden. Antes del primer entrenamiento responden 503 (`No active model version`).

`artifacts/modelo_rondas.joblib` es el modelo que produjo el notebook. Queda en el repositorio como referencia para las pruebas de paridad, pero la API no lo usa.

### Probar desde Swagger

1. `POST /auth/login` con `ADMIN_EMAIL` y `ADMIN_PASSWORD`. Copia el `access_token`.
2. Pulsa **Authorize** y pega el token.
3. `POST /predict` con el cuerpo de ejemplo:
   ```json
   {
     "year": 2025, "announced_date": "2025-03-14", "founded_year": 2021,
     "stage": "Seed", "sector": "Fintech", "country": "United States",
     "company_domain": "acme.io", "city": "New York",
     "investor_count": 3, "lead_investor": "Y Combinator",
     "news_mentions": 2, "news_source": "techcrunch.com",
     "prev_rounds": 1, "prev_amount_usd": 1500000
   }
   ```
   Son obligatorios `year`, `announced_date` (del mismo año que `year`), `founded_year`, `stage`, `sector`, `country` y `company_domain`. La respuesta trae:
   - `estimated_amount_usd`: el monto estimado.
   - `estimated_log10`: el mismo valor en log10.
   - `range_usd`: el estimado × / ÷ 1,5.
   - `model_version`: la versión que predijo.
   - `warning`: un aviso cuando `stage` es `Undisclosed`.
   - `warnings`: un elemento `{"code": "unknown_category", "field", "value"}` por cada valor categórico que el modelo no conoce.

   Los textos categóricos deben coincidir tal cual con `GET /options` (vocabulario del modelo activo, que cambia cuando un reentrenamiento se activa). `news_source` son dominios, p. ej. `techcrunch.com`. `company_domain` se normaliza (minúsculas, sin `http(s)://`, `www.` ni ruta). Si llega `prev_amount_usd`, `n_prev_rounds` es al menos 1.

   **Historial de la empresa:** si `company_domain` existe en `funding_rounds`, se usan sus rondas con `year <=` el año de la ronda nueva que se predice.

### Predicciones y resultado real: una sola tabla

Las filas cargadas desde CSV y las predicciones se guardan en la misma tabla, `funding_rounds`. La columna `origin` dice de dónde vino cada fila (`upload` o `prediction`). Cada fila tiene dos resultados:

| Columna | Qué guarda | Fila de un CSV | Fila de una predicción |
|---|---|---|---|
| `predicted_amount_usd` | resultado de la IA | vacía | el monto que predijo el modelo |
| `amount_usd` | resultado real | el monto del archivo | vacía hasta que alguien la llena con `PATCH /predictions/{id}/actual` |

Mientras una predicción no tiene monto real (`amount_status = "pending"`), no cuenta para nada: ni para entrenar, ni para el historial de la empresa, ni para `GET /options`. Cuando alguien llena el monto real, la fila pasa a `verified` y desde el próximo `/retrain` es una ronda más. **Nunca se entrena con lo que generó la IA.**

## Demo del flujo del docente

La base empieza vacía y el dataset se carga en tres partes desde la interfaz o con el script: **60 %**, **30 %** y **10 %**, con un entrenamiento después de cada carga.

```bash
python scripts/teacher_demo.py prepare            # escribe data/demo/carga_1.csv, carga_2.csv y carga_3.csv
docker compose down -v                            # ¡borra la base! La demo empieza con la base vacía
docker compose up -d --build
python scripts/teacher_demo.py run                # --url http://localhost:8001 si cambiaste API_PORT
```

`prepare` divide el CSV en el orden del archivo. A `carga_2` y `carga_3` les agrega copias de filas de `carga_1`, que cuentan como duplicadas, y filas rotas, que cuentan como inválidas, para que cada carga muestre los tres contadores. Las filas rotas tienen una fecha ilegible, un `investor_count` que no es número, el `company_domain` vacío o un `founded_year` posterior a `year`. Resultado obtenido:

| Paso | Carga (enviadas → nuevas / duplicadas / inválidas) | Modelo |
|---|---|---|
| Inicio | base vacía, sin modelo | `/predict` y `/options` responden 503 |
| `carga_1.csv` (60 %) → entrenar | 12.136 → 12.136 / 0 / 0 | v1 **activa** · R² 0,6218 · MAE_log 0,3590 |
| `carga_2.csv` (30 %) → reentrenar | 6.148 → 6.068 / 30 / 50 | v2 **activa** · R² 0,6016 · MAE_log 0,3629 |
| `carga_3.csv` (10 %) → reentrenar | 2.043 → 2.023 / 10 / 10 | v3 **activa** · R² 0,6153 · MAE_log 0,3504, igual que el notebook |

Al final, `funding_rounds` tiene 20.227 filas: cada fila original una sola vez y en el orden del archivo. Por eso el último entrenamiento ve los mismos datos que el notebook.

### Cómo funciona `/retrain`

- Cada reentrenamiento usa las filas reales de `funding_rounds` (las de CSV y las predicciones con monto real) para calcular las variables de historial, como `n_prev_rounds`, `prev_log_amount` y `lead_freq`.
- La **partición 80/20 estratificada nueva** (`random_state=42`) solo incluye las rondas usables: `amount_status == "verified"` y `amount_usd` de al menos 1.000 USD. Una ronda `not_disclosed` o `failed_check` cuenta para el historial de su empresa, pero no entra ni en el entrenamiento ni en el test.
- Entrena con los hiperparámetros ganadores del notebook, sin repetir la búsqueda.
- La versión nueva se activa solo si `MAE_log_nuevo <= MAE_log_activo + 0.01`, comparando con el MAE **guardado** de la versión activa. Si no, se guarda inactiva y se avisa en `message`.
- **Límite:** cada versión se mide sobre su propio test. Una diferencia pequeña de MAE puede deberse al sorteo de la partición y no solo al modelo.
- Un reentrenamiento que falla, por cualquier motivo, no toca el modelo activo.

### Formato del CSV de entrenamiento

- **Columnas obligatorias:** `announced_date`, `year`, `company_domain`, `founded_year`, `stage`, `sector`, `country`, `city`, `lead_investor`, `investor_count`, `news_mentions`, `news_source`, `amount_usd`, `amount_status`.
- **Opcionales:** `round_id`, `company_name`, `news_url`, `fliar_profile_url`.
- **Archivo:** extensión `.csv` y como máximo 20 MB.
- **El archivo completo se rechaza con 422** solo si no se puede leer o le faltan columnas obligatorias.
- **Cada fila se revisa por separado** y se cuenta una sola vez en la respuesta:

  | Campo | Qué cuenta | ¿Se guarda? |
  |---|---|---|
  | `rows` | filas enviadas | — |
  | `rows_inserted` | filas nuevas y válidas | sí |
  | `rows_duplicated` | filas que ya están en la base o que se repiten dentro del mismo archivo | no |
  | `rows_rejected` | filas inválidas | no |

  Siempre se cumple `rows = rows_inserted + rows_duplicated + rows_rejected`.
- **Fila inválida:**
  - `announced_date` vacía o ilegible, o un `year` distinto del año de `announced_date`;
  - un número que no es número, un entero con decimales o un valor infinito;
  - `founded_year` nulo, o `company_age` negativa (`founded_year` posterior a `year`);
  - `company_domain`, `stage` o `amount_status` vacíos.
- **Fila duplicada:** tiene el mismo `round_id` que otra, o el mismo **hash de fila** (`row_hash`, SHA-256 de todos sus valores sin distinguir mayúsculas ni espacios en los extremos).
- **`news_excerpt`:** contiene el monto escrito (fuga de datos), así que nunca se usa para entrenar y no se guarda en la base de datos. Sí queda en la copia del CSV original que se guarda en `UPLOADS_DIR`, porque esa copia se guarda tal cual. Si no quieres que quede guardado, quita la columna antes de subir el archivo.

## Desarrollo local (sin Docker)

Requisitos: Python 3.12 y PostgreSQL 16.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # DATABASE_URL debe apuntar a tu PostgreSQL
alembic upgrade head
uvicorn app.main:app --reload
```

### Variables de entorno

| Variable | Descripción |
|---|---|
| `DB_PASSWORD` | contraseña de PostgreSQL (la usa docker compose) |
| `DATABASE_URL` | `postgresql+psycopg://usuario:clave@host:5432/base`; en Docker se calcula sola |
| `JWT_SECRET` | secreto para firmar los tokens; **al menos 32 caracteres** |
| `JWT_ALGORITHM` / `JWT_EXPIRE_MINUTES` | `HS256` / `60` |
| `ADMIN_EMAIL` / `ADMIN_PASSWORD` | admin que se crea al arrancar si no existe |
| `ARTIFACTS_DIR` | carpeta de los modelos (`./artifacts`) |
| `UPLOADS_DIR` | copia de los CSV subidos (`./data/uploads`) |
| `CORS_ORIGINS` | orígenes permitidos, separados por comas |
| `API_PORT` | puerto del host en docker compose (8000 por defecto) |

`.env` nunca va en git.

## Pruebas

```bash
pytest -q
```

- Las pruebas de repositorios usan un **PostgreSQL real**; se saltan si no hay `TEST_DATABASE_URL`:
  ```bash
  docker run -d --rm --name fundcast-test-db -e POSTGRES_PASSWORD=test \
    -e POSTGRES_DB=fundcast_test -p 55432:5432 postgres:16
  TEST_DATABASE_URL=postgresql+psycopg://postgres:test@127.0.0.1:55432/fundcast_test pytest -q
  ```
- La prueba lenta que reproduce las métricas del notebook se salta si el CSV no está en `data/`.
- `tests/integration/test_openapi_export.py` falla si `docs/openapi.json` quedó desactualizado. Para regenerarlo: `python -m scripts.export_openapi`.

## Arquitectura

Es una arquitectura hexagonal (puertos y adaptadores):

```
app/
├── domain/            entidades y reglas de negocio (solo biblioteca estándar)
├── application/
│   ├── ports/         interfaces: predictor, trainer, repositorios, storage, seguridad
│   └── use_cases/     predict_round, retrain_model, upload_training_file, login, ...
├── adapters/
│   ├── inbound/api/   FastAPI: routers, esquemas, JWT y roles
│   └── outbound/      ml/ (scikit-learn), postgres/ (SQLAlchemy), security/, storage/
├── config.py          settings desde variables de entorno
└── main.py            composición: conecta puertos y adaptadores
```

**Regla de dependencias:**
- `domain` no importa nada.
- `application` solo importa `domain` y los puertos.
- Los routers solo llaman a casos de uso.
- scikit-learn, pandas, joblib y SQLAlchemy solo aparecen en `adapters/outbound`.

`tests/unit/test_architecture.py` hace cumplir estas reglas.

**Otros documentos:**
- Base de datos: [`db/schema.sql`](db/schema.sql) y el [diagrama ER](db/er-diagram.md).
- Seguridad:
  - Las contraseñas se guardan con bcrypt.
  - `joblib.load` solo se aplica a los artefactos propios del proyecto, nunca a archivos subidos.
  - Los archivos subidos se guardan con un nombre generado por el servidor.

## Flujo de trabajo

- **Ramas (Git Flow):** `main` para las entregas, `develop` para la integración y una rama `feature/*` por paso.
- **Commits:** siguen Conventional Commits.
- **Pull Requests:** cada uno se revisa con IA (CodeRabbit, comentando `@coderabbitai review`). Los hallazgos válidos se corrigen con pruebas y se responden en el hilo.
