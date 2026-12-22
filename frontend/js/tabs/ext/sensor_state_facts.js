// @ts-check
/**
 * Names and meanings of the stored facts, for people. The store decides which facts exist and gives their values; a meaning or unit the
 * store gives itself wins over the text here, and a fact without an entry is shown under its stored name.
 */

/** Groups of the facts card in reading order. @type {Record<string, string>} */
export const GROUPS = {
  object_visibility: 'Visibility', object_camera: 'Camera', object_radar: 'Radar', object_lidar: 'Lidar', object_path: 'Road and path', object_motion: 'Motion',
  object_history: 'History', object: 'Label', track: 'Track', frame: 'Frame', recording: 'Recording',
};

/** Groups open at the start. */
export const OPEN_GROUPS = ['object_visibility', 'object_path'];

/** column -> [name, meaning]. @type {Record<string, [string, string]>} */
export const FACTS = {
  camera_visibility: ['visibility', 'Could the camera see the object, and if not, why. Checked in this order: outside the view, hidden by traffic, partly visible, visible. Only labelled objects count as hiding: "visible" can still be behind a wall, a tree or something without a label. Experimental.'],
  hidden_by_traffic_share: ['covered by traffic', 'Share of the part of the box inside the image that nearer labelled boxes cover, 0 to 1. Boxes are bigger than the objects, so this is on the high side.'],
  hidden_by_object_key: ['covered most by', 'The labelled object that covers most of the box.'],
  confirmed_by_points: ['confirmed by points', 'Enough lidar or radar points in the box to say that something is there. No means "not confirmed", not "does not exist".'],
  visibility_status: ['status', 'Why the visibility values are empty, or ok.'],
  best_camera: ['best camera', 'The camera that sees most of the box. Geometry only: a box inside the image can still be hidden.'],
  cameras_in_view: ['cameras in view', 'Number of counted cameras with a part of the box in the image.'],
  outside_image_share: ['outside the image', 'Share of the box outside the image of every counted camera, 0 to 1.'],
  camera_status: ['status', 'Why the camera values are empty, or ok.'],
  radar_points: ['points', 'Radar points inside the label box, enlarged by a margin on every side.'],
  radar_points_moved: ['points, moved', 'The same count after older points were shifted with the object to the time of the label.'],
  radar_scans: ['scans', 'Different scans (radar and time) among the points.'],
  radar_sensors: ['radars', 'Different radar units among the points.'],
  radar_newest_age_ms: ['newest point', 'Age of the newest point in the box at the time of the label.'],
  radar_rcs_mean_dbsm: ['mean RCS', 'Mean radar cross section of the points.'],
  radar_snr_mean: ['mean SNR', 'Mean signal to noise ratio of the points; the unit is not confirmed.'],
  radar_speed_diff_m_s: ['speed difference', 'Measured minus expected speed along the line of sight.'],
  radar_status: ['status', 'Why radar values are empty, or ok.'],
  lidar_points: ['points', 'Lidar points inside the label box, enlarged by a margin and without the points close to the ground.'],
  lidar_length_cover: ['length covered', 'Part of the length of the box that has lidar points, 0 to 1.'],
  lidar_blocked_share: ['blocked rays', 'Share of the lidar rays towards the box that stop in front of it. Experimental.'],
  lidar_status: ['status', 'Why the lidar values are empty, or ok.'],
  speed_m_s: ['speed', 'Speed over ground from the track.'],
  vx_m_s: ['speed forward', 'Speed over ground along our forward axis.'],
  vy_m_s: ['speed to the left', 'Speed over ground along our left axis.'],
  turn_rate_deg_s: ['turn rate', 'How fast the object turns, left positive.'],
  direction: ['direction', 'Direction of travel against the path we drove: same, oncoming, crossing or standing.'],
  road_place: ['road place', 'Estimate from the path we drove (no map, no lane detector). Along our road, across it (crossing road, turning), or beside it (farther away, or a pedestrian).'],
  lane_rel: ['lane', 'Estimate: 0 our lane, 1 the next to the left, -1 to the right. Only for objects along our road.'],
  path_beyond_m: ['beyond our path', '0: the object stands beside the path we really drove. More: it is this far past its end (or before its start), on the short extension that is only an estimate.'],
  path_distance_m: ['distance along our path', 'From our car to the object along the path, negative = behind us.'],
  path_offset_m: ['offset to our path', 'Sideways distance to the path we really drove, left positive. Estimate.'],
  heading_to_path_deg: ['heading to our path', 'Heading of the box minus the direction of our path at the nearest point.'],
  in_ego_path: ['in our way', 'The box reaches into the strip one lane wide around the path we really drove.'],
  entered_ego_lane: ['moved into our lane', 'Came from the next lane into ours. Says something about the object only while we keep our lane.'],
  entered_ego_lane_s: ['moved in since', 'Time since the object came into our lane.'],
  motion_status: ['status', 'Why the speed is empty, or ok.'],
  path_status: ['path status', 'Beyond our path: the object is farther than the path we drove and its short extension, so there is no estimate.'],
  seen_by: ['seen by', 'Sensors with points in the box.'],
  seen_again: ['seen again', 'Points came back after at least one label without any.'],
  seen_again_s: ['seen again since', 'Time since the points came back.'],
  camera_again: ['visible again', 'The camera sees it now, after traffic had hidden it for at least one label.'],
  camera_again_s: ['visible again since', 'Time since traffic no longer hides it.'],
  camera_gap_s: ['was hidden for', 'From the first hidden label to the first visible one.'],
  track_age_s: ['track age', 'Time since the first label of the track.'],
  track_gap_s: ['gap before', 'Time since the previous label of the track.'],
  history_status: ['status', 'Why the history values are empty, or ok.'],
  class: ['class', 'Class of the label.'],
  source_class: ['original class', 'Class name as the labels give it.'],
  kind: ['kind', 'object, or ignore for a region that does not count.'],
  label_vx_m_s: ['labelled speed forward', 'Speed as the labels give it.'],
  label_vy_m_s: ['labelled speed to the left', 'Speed as the labels give it.'],
  track_min_distance_m: ['closest distance of the track', 'Smallest distance of the track in the recording.'],
  track_frames: ['frames of the track', 'Number of labelled frames of the track.'],
  distance_m: ['distance', 'Distance from the rear axle to the box centre on the ground.'],
  bearing_deg: ['bearing', 'Direction to the box centre, left positive.'],
  label_occlusion: ['occlusion (labeller)', 'What the labellers said; a separate value, to compare with the computed visibility. Unknown for automatic labels.'],
  label_truncation: ['truncation (labeller)', 'What the labellers said.'],
  track_id: ['track', 'Track number in the original labels.'],
  brake_light: ['brake light', 'As labelled.'],
  turn_left: ['left indicator', 'As labelled.'],
  turn_right: ['right indicator', 'As labelled.'],
  yaw_deg: ['heading', 'Heading of the box, 0 = our forward direction, left positive.'],
  length_m: ['length', 'Size of the label box.'],
  width_m: ['width', 'Size of the label box.'],
  height_m: ['height', 'Size of the label box.'],
  x_m: ['x', 'Forward from the rear axle.'],
  y_m: ['y', 'To the left.'],
  z_m: ['z', 'Up from the ground.'],
  ego_speed_m_s: ['our speed', 'Speed of our car.'],
  frame_index: ['frame', 'Number of the labelled frame in the recording.'],
};

/** Not worth a line in the card: keys, and values shown elsewhere. */
export const SKIP = new Set(['object_key', 'recording_key', 'frame_key', 'track_key', 'key_source', 'label_set', 'frame_clock', 'labelled', 'frame_time_ns', 'start_ns', 'track_first_ns', 'track_last_ns']);

/** @param {string} name */
export function factName(name) {
  return Object.hasOwn(FACTS, name) ? FACTS[name][0] : name.replace(/(?<=.)_(m_s2|m_s|deg_s|dbsm|kmh|deg|ms|ns|m|s)$/, '').replace(/_/g, ' ');       // the unit is shown beside the value
}

/** Name in a list of all facts, where "points" alone would not say of which sensor. @param {string} name @param {string} group */
export function fullName(name, group) {
  const g = { object_radar: 'radar', object_lidar: 'lidar' }[group];
  const n = factName(name);
  return g && !n.includes(g) ? `${g} ${n}` : n;
}

/** Meaning and stored name, for the tooltip. @param {string} name @param {string} [fromStore] */
export function factMeaning(name, fromStore) {
  const m = fromStore || (Object.hasOwn(FACTS, name) ? FACTS[name][1] : 'The store gives no description of this fact.');
  return `${m}\nStored as ${name}.`;
}

/** Words for stored values that read badly. @type {Record<string, string>} */
const VALUES = {
  partly_visible: 'partly visible', hidden_by_traffic: 'hidden by traffic', hidden_by_other: 'hidden by something else', outside_view: 'outside the view',
  'radar+lidar': 'radar and lidar', none: 'neither', lane: 'along our road', across: 'across our road', beside: 'beside the road', same: 'same direction',
  out_of_path: 'beyond our path', no_track: 'no track', no_sensor: 'no sensor data',
};

/** @param {any} v */
export function plainValue(v) {
  return typeof v === 'string' && Object.hasOwn(VALUES, v) ? VALUES[v] : v;
}

/** @param {number | null | undefined} lane */
export function laneText(lane) {
  if (lane === null || lane === undefined) return 'no lane';
  if (lane === 0) return 'our lane';
  const n = Math.abs(lane);
  return `${n === 1 ? 'next lane' : `${n} lanes`} to the ${lane > 0 ? 'left' : 'right'}`;
}
