"""Fails if a program or DLL in the folder imports something Windows 8.1 lacks.

A short deny list of known offenders, not a proof that everything else exists.
"""
import pathlib
import sys

import pefile

DLLS = {"d3d12.dll", "bcryptprimitives.dll", "directml.dll", "dxcore.dll"}
FUNCTIONS = {
    "ProcessPrng", "SetThreadDescription", "GetThreadDescription", "GetTempPath2W",
    "VirtualAlloc2", "MapViewOfFile3", "GetDpiForWindow", "GetDpiForSystem",
    "GetSystemMetricsForDpi", "SetThreadDpiAwarenessContext", "CreatePseudoConsole",
}

bad = []
files = [p for p in pathlib.Path(sys.argv[1]).iterdir() if p.suffix.lower() in (".exe", ".dll")]
for path in files:
    pe = pefile.PE(str(path))
    for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
        dll = entry.dll.decode().lower()
        if dll in DLLS:
            bad.append(f"{path.name} imports {dll}")
        bad += [
            f"{path.name} imports {f.name.decode()}"
            for f in entry.imports
            if f.name and f.name.decode() in FUNCTIONS
        ]

print(f"checked {len(files)} files")
if bad or not files:
    sys.exit("\n".join(bad) or "nothing to check")
