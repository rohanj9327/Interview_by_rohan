"""AI interview simulator."""

import os
import sys

# Some antivirus web shields (e.g. Avast: \\.\aswMonFltProxy\...) inject SSLKEYLOGFILE into every
# process. On Windows, Python's bundled OpenSSL then aborts on the first HTTPS connection with
# "OPENSSL_Uplink: no OPENSSL_Applink", taking down LLM, Tavily and TTS calls. Drop it for this
# process only; it is a debugging aid and nothing here needs it.
if sys.platform == "win32":
    os.environ.pop("SSLKEYLOGFILE", None)
