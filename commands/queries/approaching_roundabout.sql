-- title: Approaching a roundabout
-- purpose: Objects and boxes during the 10 seconds before ego enters a roundabout.
-- needs: facts per second (table frame_scene, from the scene stream of the dataset; without the stream the value is unknown and the output says why)
-- read: roundabout_in_s is the time to the next roundabout second. A frame with no value is unknown, not outside. The last 10 s of a recording cannot show a roundabout that starts after the end; the output counts these frames.
roundabout_in_s > 0 AND roundabout_in_s <= 10
