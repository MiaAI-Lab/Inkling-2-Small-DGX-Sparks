#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(dirname -- "$(readlink -f -- "$0")")"
export FABRIC_EXPECT=ring
# Honor caller env TF_ROCE first, then .env TF_ROCE, before defaulting to 1.
if [[ -z "${TF_ROCE+set}" && -f "${SCRIPT_DIR}/.env" ]]; then
  _env_roce=""
  _sq="'"
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    if [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?TF_ROCE=(.*)$ ]]; then
      _val="${BASH_REMATCH[2]}"
      if [[ "$_val" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ ]]; then
        _env_roce="${BASH_REMATCH[1]}"
      elif [[ "$_val" =~ ^${_sq}([^${_sq}]*)${_sq}[[:space:]]*(#.*)?$ ]]; then
        _env_roce="${BASH_REMATCH[1]}"
      else
        _val="${_val%%#*}"
        _env_roce="${_val%"${_val##*[![:space:]]}"}"
      fi
    fi
  done < "${SCRIPT_DIR}/.env"
  if [[ -n "$_env_roce" ]]; then
    export TF_ROCE="$_env_roce"
  fi
  unset _line _val _sq _env_roce
fi
export TF_ROCE="${TF_ROCE:-1}"
export TP=4
exec "${SCRIPT_DIR}/start.sh" "$@"
