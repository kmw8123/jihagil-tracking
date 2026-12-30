#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
plutil -lint App/Info.plist
plutil -lint App/PrivacyInfo.xcprivacy
swift Icon.swift
xcodegen generate --spec project.yml
