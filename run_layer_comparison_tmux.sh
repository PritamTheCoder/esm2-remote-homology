#!/usr/bin/env bash
# Runs layer_comparison.py inside a detached tmux session, so it keeps
# running independent of this shell.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION_NAME="esm-layer-comparison"
LOG_FILE="$PROJECT_DIR/results/layer_comparison.log"

mkdir -p "$PROJECT_DIR/results"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "Session '$SESSION_NAME' is already running."
    echo "Attach:  tmux attach -t $SESSION_NAME"
    exit 0
fi

tmux new-session -d -s "$SESSION_NAME" \
    "cd '$PROJECT_DIR' && .venv/bin/python3 layer_comparison.py 2>&1 | tee '$LOG_FILE'; \
     echo; echo '--- finished (exit code '\$?') — press any key to close this pane ---'; read -n 1"

echo "Started tmux session '$SESSION_NAME'."
echo "Attach:   tmux attach -t $SESSION_NAME"
echo "Tail log: tail -f '$LOG_FILE'"
echo "Kill:     tmux kill-session -t $SESSION_NAME"
