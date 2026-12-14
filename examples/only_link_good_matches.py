"""Change one line in the source of slam_toolbox 2.10.0, before building it:

    python3 examples/only_link_good_matches.py src/slam_toolbox/lib/karto_sdk/src/Mapper.cpp

A robot's first scan is compared with the scans of every other robot, and then linked to that
robot's first scan, however bad the match. This makes it link only good matches, using the check
that slam_toolbox already has one line later.
"""

import sys
from pathlib import Path

LINK = ("\n      LinkScans(pSensorManager->GetScan(rCandidateSensorName, 0), pScan, bestPose, "
        "covariance);")
GOOD = "\n      if (response > m_pMapper->m_pLinkMatchMinimumResponseFine->GetValue()) {"

if len(sys.argv) != 2:
    sys.exit(__doc__)
path = Path(sys.argv[1])
text = path.read_text()
if text.count(LINK) != 1 or text.count(GOOD) != 1:
    sys.exit(f"{path} is not what I expected. It may be another version, or already changed.")
path.write_text(text.replace(LINK, "").replace(GOOD, GOOD + LINK.replace("\n", "\n  ")))
print(f"Changed {path}")
