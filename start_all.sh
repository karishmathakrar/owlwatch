#!/bin/bash
# Start all services for the Elderly Care Co-Pilot
# Usage: bash start_all.sh

set -e

echo "=== Elderly Care Co-Pilot — Starting All Services ==="

# 1. GLiNER PII Redaction Service (port 5001)
echo "[1/3] Starting GLiNER service on port 5001..."
python brain/gliner_service.py &
GLINER_PID=$!
echo "      PID: $GLINER_PID"

# Wait for GLiNER to load (model download + warmup)
echo "      Waiting for GLiNER model to load..."
for i in $(seq 1 30); do
    if curl -s http://localhost:5001/health > /dev/null 2>&1; then
        echo "      GLiNER service ready!"
        break
    fi
    if [ $i -eq 30 ]; then
        echo "      WARNING: GLiNER service did not start in 30s. Continuing anyway."
    fi
    sleep 1
done

# 2. BLE Heart Rate Monitor (background)
echo "[2/3] Starting BLE heart rate monitor..."
python pi/ble_hr.py &
BLE_PID=$!
echo "      PID: $BLE_PID"

# 3. Flask Dashboard (foreground, port 5000 + HTTPS 5443)
echo "[3/3] Starting Flask dashboard on port 5000..."
echo ""
echo "=== All services started ==="
echo "  GLiNER:    http://localhost:5001 (PID $GLINER_PID)"
echo "  Dashboard: http://localhost:5000 (foreground)"
echo "  Hologram:  https://localhost:5443/avatar/hologram.html"
echo "  Caregiver: http://localhost:5000/caregiver"
echo ""

python pi/dashboard.py

# Cleanup on exit
kill $GLINER_PID $BLE_PID 2>/dev/null
