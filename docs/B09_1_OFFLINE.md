# B.09.1: Offline map acquisition

Use the dated Vietnam extract already downloaded and the cached Hanoi boundary. The new --source-pbf flag streams a padded bounding-box highway extract and delegates walking-network filtering and exact polygon trimming to the existing OSMnx pipeline. --no-render skips unnecessary projection after saving. No Overpass or Nominatim requests occur in offline map mode; uv may require Internet to install osmium.

Validation: run the unit tests with osmium, then generate hanoi_full_walk.graphml and render the existing Bad Apple frame. Verify the original PBF and urban graph are unchanged. Compare timing and RAM on actual Hanoi data. Synthetic PBF integration and country-scale performance require verification on a machine with osmium and OSMnx installed.
