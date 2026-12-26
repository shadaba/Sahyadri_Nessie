"""Region file for another fibre-assignment realisation: OBS recomputed from the FBA_Wnn bits.

    python fba_setk.py IN_k0.parquet OUT_kK.parquet K
"""
import json
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from extract_region import fba_observed  # noqa: E402

src, out, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = pq.read_table(src)
t = t.set_column(t.column_names.index("OBS"), "OBS", pa.array(fba_observed(t, k)))
md = dict(t.schema.metadata)
meta = json.loads(md[b"region"])
meta["fba_k"] = k
md[b"region"] = json.dumps(meta).encode()
pq.write_table(t.replace_schema_metadata(md), out)
print(f"{out}: realisation {k}, observed fraction {np.mean(t['OBS'].to_numpy()):.4f}")
