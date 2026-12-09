# Predicciones

API con FastAPI que carga un modelo de regresión ya entrenado (`finalized_mode.sav`) y predice la renta diaria de bicicletas a partir de un CSV. Proyecto académico (UTEC Tulancingo, 2022), sin mantenimiento.

## Endpoints

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/` | Mensaje de comprobación. |
| POST | `/predict` | Recibe un CSV (campo `file`) y devuelve `{"predictions": [...]}`. |
| POST | `/error` | Recibe el mismo CSV y devuelve `mse`, `rmse` y `r2` de las predicciones contra la columna `rentals`. |

El CSV debe traer estas columnas: `season`, `mnth`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed` y `rentals` (valor real).

## Ejecutar

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install fastapi uvicorn python-multipart scikit-learn pandas numpy
uvicorn main:app --reload
```

```bash
curl -F "file=@datos.csv" http://127.0.0.1:8000/predict
```

La documentación interactiva queda en `http://127.0.0.1:8000/docs`.

## Notas

- `requirements.txt` fija `sklearn==0.0.post1`, un paquete de PyPI ya obsoleto; instala `scikit-learn` como en el bloque de arriba. Tampoco incluye `uvicorn` ni `python-multipart`, que FastAPI necesita para servir y para recibir archivos.
- El modelo es un pickle generado con la versión de scikit-learn de 2022; con una versión más nueva puede mostrar un aviso de compatibilidad.
- La API acepta peticiones de cualquier origen (CORS `*`). Está pensada para uso local.

## Licencia

GPL-3.0. Ver [LICENSE](LICENSE).
