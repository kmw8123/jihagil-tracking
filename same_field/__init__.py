"""Session-held magnetic first position estimates, training records only."""
from magnetic_fix import HERE as PARENT, LOCAL as INPUT, SITES, check, digest

HERE=PARENT.parent/'same_field'
LOCAL=INPUT.parent/'same-field-01'
