#!/bin/sh
set -e

echo "Ma'lumotlar bazasi migratsiyalari bajarilmoqda..."
python manage.py migrate --noinput

echo "Statik fayllar yig'ilmoqda..."
python manage.py collectstatic --noinput

if [ "${AUTO_LOAD_SAMPLES}" = "True" ] || [ "${AUTO_LOAD_SAMPLES}" = "true" ]; then
    echo "Namuna hujjatlar tekshirilmoqda..."
    python manage.py load_samples || true
fi

PORT_TO_BIND="${PORT:-8000}"
echo "Server ishga tushirilmoqda (Gunicorn 1 worker, 4 thread, port ${PORT_TO_BIND})..."
exec gunicorn config.wsgi:application \
    --bind "0.0.0.0:${PORT_TO_BIND}" \
    --workers 1 \
    --threads 4 \
    --timeout 180 \
    --access-logfile - \
    --error-logfile -
