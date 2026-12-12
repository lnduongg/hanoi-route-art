# B.10: Full Hanoi composition

The offline GraphML and first full-city render succeeded. The former layout mapped a rectangular frame onto the city bounding box and clipped large parts of the silhouette. This change uses a separate interior art viewport with exact polygon containment, a stable aspect ratio and no drawn rectangle. City and zoom outputs use the same routes, with dimmer background styling. This preserves the city dataset while accepting that the art covers only part of it.

Run the unit tests and render the existing frame using full_hanoi. Compare the four new images to the previous ones. Check that the character is recognizable, no artificial frame border appears, routes follow roads, and zoom is stable for another frame. Inspect skipped paths and distances. The layout search was tested on synthetic polygons; actual Hanoi placement and rendering need acceptance testing. No new PBF import is needed.
