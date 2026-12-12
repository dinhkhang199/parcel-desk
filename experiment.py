"""Shared query specification for the runner and evidence replay."""
VERSIONS = ("baseline", "encoder_only", "fixed")
CASES = [
    ("clean", "Track PX-1042", "delivered"),
    ("punctuation", "Track PX-1042.", "delivered"),
    ("parentheses", "Track (PX-2186).", "in transit"),
    ("case", "Track px-2186", "in transit"),
    ("unknown", "Track PX-9999", "not found"),
    ("longer", "Track PX-10420", "ask for one parcel ID"),
    ("two", "Compare PX-1042 and PX-2186", "ask for one parcel ID"),
]
