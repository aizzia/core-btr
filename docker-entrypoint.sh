#!/bin/sh
set -eu

case "${1:-}" in
  demo|audit|serve|-h|--help|--version)
    exec tabsense "$@"
    ;;
  "")
    exec tabsense serve --host 0.0.0.0 --port 8000
    ;;
  *)
    exec "$@"
    ;;
esac
