import os

# DeepEval sends anonymous usage telemetry by default; the eval doesn't need it.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
