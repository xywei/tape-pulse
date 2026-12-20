#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKER_DIR="${ROOT_DIR}/worker"
DB_NAME="tape-pulse-db"
DEPLOY_TOML="${WORKER_DIR}/wrangler.deploy.toml"

export WRANGLER_HIDE_BANNER=true

echo "==> [1/4] Ensuring Cloudflare D1 database '${DB_NAME}' exists..."
cd "${WORKER_DIR}"

DB_ID="$(wrangler d1 list --json | node -e '
  const list = JSON.parse(require("fs").readFileSync(0, "utf8"));
  const hit = list.find((d) => d.name === process.argv[1]);
  if (hit) process.stdout.write(hit.uuid);
' "${DB_NAME}")"

if [[ -z "${DB_ID}" ]]; then
  echo "    Creating D1 database '${DB_NAME}'..."
  wrangler d1 create "${DB_NAME}" >/dev/null
  DB_ID="$(wrangler d1 list --json | node -e '
    const list = JSON.parse(require("fs").readFileSync(0, "utf8"));
    const hit = list.find((d) => d.name === process.argv[1]);
    if (hit) process.stdout.write(hit.uuid);
  ' "${DB_NAME}")"
fi

if [[ -z "${DB_ID}" ]]; then
  echo "Error: could not resolve D1 database_id for '${DB_NAME}'." >&2
  exit 1
fi
echo "    Resolved ${DB_NAME} -> ${DB_ID}"

# Generate gitignored deploy config without mutating tracked worker/wrangler.toml
sed "s|REPLACE_WITH_D1_DATABASE_ID|${DB_ID}|g" "${WORKER_DIR}/wrangler.toml" > "${DEPLOY_TOML}"

echo "==> [2/4] Applying worker/schema.sql to remote D1..."
wrangler d1 execute "${DB_NAME}" --remote --yes --config "${DEPLOY_TOML}" --file "${WORKER_DIR}/schema.sql"

echo "==> [3/4] Seeding initial live market headlines via local Wasm V8..."
node "${ROOT_DIR}/scripts/seed_d1.mjs" --remote --config "${DEPLOY_TOML}" --limit 40

echo "==> [4/4] Deploying TapePulse Worker to Cloudflare Workers Free Plan..."
wrangler deploy --config "${DEPLOY_TOML}"

echo "==> Done! TapePulse is live."
