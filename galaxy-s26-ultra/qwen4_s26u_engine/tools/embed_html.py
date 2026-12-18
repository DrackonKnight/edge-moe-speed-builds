#!/usr/bin/env python3
"""Embed src/web/index.html as a C byte array in src/host/web_ui.h."""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = os.path.join(root, "src", "web", "index.html")
dst = os.path.join(root, "src", "host", "web_ui.h")

data = open(src, "rb").read()
with open(dst, "w", encoding="utf-8") as f:
    f.write("#ifndef QW4_WEB_UI_H\n#define QW4_WEB_UI_H\n#include <stddef.h>\n#include <stdint.h>\n")
    f.write("static const uint8_t QW4_INDEX_HTML[] = {\n")
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i + 16])
        f.write(f"    {chunk},\n")
    f.write("    0x00\n};\n")
    f.write(f"static const size_t QW4_INDEX_HTML_LEN = {len(data)}U;\n#endif\n")
print(f"Embedded {len(data)} bytes -> {dst}")
