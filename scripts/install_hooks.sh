#!/usr/bin/env bash
set -euo pipefail

HOOK_PATH=".git/hooks/pre-commit"
cat > "$HOOK_PATH" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "[pre-commit] Running adaptive-rag-recovery fast harness..."
bash scripts/harness.sh
EOF

chmod +x "$HOOK_PATH" scripts/harness.sh scripts/install_hooks.sh
echo "Installed git pre-commit hook at $HOOK_PATH"
