"""artifacts/live_cells.json -> docs/cells.js for the website."""
import json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
(R / "docs" / "cells.js").write_text("window.CELLRES=" + json.dumps(json.load(open(R / "artifacts" / "live_cells.json"))) + ";\n")
