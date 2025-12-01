#!/bin/bash
echo "Starting backend..."
python backend/server.py > backend.log 2>&1 &
BACKEND_PID=$!

echo "Starting frontend..."
cd webpage-dermaid
npm run dev > ../nextjs.log 2>&1 &
FRONTEND_PID=$!

echo "DermAid is running."
echo "Backend PID: $BACKEND_PID"
echo "Frontend PID: $FRONTEND_PID"
echo "Backend: http://localhost:5000"
echo "Frontend: http://localhost:3000"

wait
