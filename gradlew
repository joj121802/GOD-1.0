#!/usr/bin/env sh
# Lightweight bootstrap: starts Gradle 9.9.3 without bundling the binary wrapper JAR.
set -eu
GRADLE_VERSION="9.9.3"
if command -v gradle >/dev/null 2>&1; then
  exec gradle "$@"
fi
BASE_DIR="${GRADLE_USER_HOME:-$HOME/.gradle}/god-bootstrap"
GRADLE_HOME="$BASE_DIR/gradle-$GRADLE_VERSION"
if [ ! -x "$GRADLE_HOME/bin/gradle" ]; then
  mkdir -p "$BASE_DIR"
  ZIP_PATH="$BASE_DIR/gradle-$GRADLE_VERSION-bin.zip"
  echo "Baixando Gradle $GRADLE_VERSION..."
  if ! command -v curl >/dev/null 2>&1 || ! command -v unzip >/dev/null 2>&1; then
    echo "Erro: instale curl e unzip ou instale Gradle $GRADLE_VERSION no PATH." >&2
    exit 1
  fi
  curl -fL "https://services.gradle.org/distributions/gradle-$GRADLE_VERSION-bin.zip" -o "$ZIP_PATH"
  unzip -q -o "$ZIP_PATH" -d "$BASE_DIR"
  rm -f "$ZIP_PATH"
fi
exec "$GRADLE_HOME/bin/gradle" "$@"
