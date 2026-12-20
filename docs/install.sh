#!/bin/sh
set -eu

REPO="${YALE_REPO:-AlexDFischer/lidar_viewer}"

detect_platform() {
    os="$(uname -s)"
    arch="$(uname -m)"
    case "$os" in
        Linux) os_tag="linux" ;;
        Darwin) os_tag="macos" ;;
        *)
            echo "Error: Unsupported operating system '$os'. YALE supports Linux and macOS (x86_64, arm64)." >&2
            exit 1
            ;;
    esac
    case "$arch" in
        x86_64|amd64) arch_tag="x86_64" ;;
        arm64|aarch64) arch_tag="arm64" ;;
        *)
            echo "Error: Unsupported CPU architecture '$arch'." >&2
            exit 1
            ;;
    esac
    PLATFORM="${os_tag}-${arch_tag}"
}

choose_downloader() {
    if command -v curl >/dev/null 2>&1; then
        DOWNLOADER="curl"
    elif command -v wget >/dev/null 2>&1; then
        DOWNLOADER="wget"
    else
        echo "Error: Either curl or wget is required to download YALE." >&2
        exit 1
    fi
}

download_file() {
    url="$1"
    dest="$2"
    if [ "$DOWNLOADER" = "curl" ]; then
        curl -fsSL "$url" -o "$dest"
    else
        wget -qO "$dest" "$url"
    fi
}

resolve_latest_tag() {
    latest_url="https://github.com/${REPO}/releases/latest"
    if [ "$DOWNLOADER" = "curl" ]; then
        final_url="$(curl -fsSL -o /dev/null -w '%{url_effective}' "$latest_url")"
    else
        final_url="$(wget --max-redirect=10 --spider "$latest_url" 2>&1 | sed -n 's/^Location: //p' | tail -n 1 | awk '{print $1}')"
    fi
    case "$final_url" in
        */releases/tag/*)
            printf '%s\n' "${final_url##*/releases/tag/}"
            ;;
        *)
            echo "Error: Could not determine the latest YALE release from $latest_url." >&2
            echo "Set YALE_VERSION=dev (or a specific tag such as v0.1.0) and retry." >&2
            exit 1
            ;;
    esac
}

verify_sha256() {
    archive="$1"
    checksum_file="$2"
    expected="$(awk '{print $1}' "$checksum_file")"
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$archive" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$archive" | awk '{print $1}')"
    else
        echo "Warning: neither sha256sum nor shasum found; skipping SHA-256 verification." >&2
        return 0
    fi
    if [ "$expected" != "$actual" ]; then
        echo "Error: SHA-256 checksum mismatch for $(basename "$archive")." >&2
        echo "  expected: $expected" >&2
        echo "  actual:   $actual" >&2
        exit 1
    fi
}

main() {
    detect_platform
    choose_downloader

    if [ -n "${YALE_VERSION:-}" ]; then
        case "$YALE_VERSION" in
            dev)
                TAG="dev"
                VERSION="dev"
                ;;
            v*)
                TAG="$YALE_VERSION"
                VERSION="${YALE_VERSION#v}"
                ;;
            *)
                TAG="v${YALE_VERSION}"
                VERSION="$YALE_VERSION"
                ;;
        esac
    else
        TAG="$(resolve_latest_tag)"
        VERSION="${TAG#v}"
    fi

    RELEASE_NAME="yale-${VERSION}-${PLATFORM}"
    ARCHIVE_NAME="${RELEASE_NAME}.tar.gz"
    CHECKSUM_NAME="${ARCHIVE_NAME}.sha256"
    BASE_URL="${YALE_DOWNLOAD_BASE:-https://github.com/${REPO}/releases/download/${TAG}}"

    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

    echo "Downloading YALE ${TAG} (${PLATFORM})..."
    download_file "${BASE_URL}/${ARCHIVE_NAME}" "${TMP_DIR}/${ARCHIVE_NAME}"
    download_file "${BASE_URL}/${CHECKSUM_NAME}" "${TMP_DIR}/${CHECKSUM_NAME}"

    echo "Verifying SHA-256 checksum..."
    verify_sha256 "${TMP_DIR}/${ARCHIVE_NAME}" "${TMP_DIR}/${CHECKSUM_NAME}"

    echo "Extracting ${ARCHIVE_NAME}..."
    EXTRACT_DIR="${TMP_DIR}/extracted"
    mkdir -p "$EXTRACT_DIR"
    tar -xzf "${TMP_DIR}/${ARCHIVE_NAME}" --strip-components=1 -C "$EXTRACT_DIR"

    if [ ! -f "${EXTRACT_DIR}/install.sh" ]; then
        echo "Error: Downloaded archive did not contain install.sh." >&2
        exit 1
    fi
    chmod +x "${EXTRACT_DIR}/install.sh"
    "${EXTRACT_DIR}/install.sh"
}

main "$@"
