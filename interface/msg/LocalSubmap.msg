# Immutable local submap emitted by each robot's pgo_node for centralized M02 dual-robot fusion.
std_msgs/Header header              # frame_id = "{robot}/map_local", stamp = end keyframe stamp
string robot_id                     # e.g. "diff_drive" or "ackermann"
uint32 submap_id                    # monotonic 0, 1, 2, ... per robot
uint32 start_keyframe_idx           # inclusive index in local PGO
uint32 end_keyframe_idx             # inclusive index in local PGO

geometry_msgs/Pose local_pose       # T_{map_local <- submap_origin} (current local PGO estimate)
geometry_msgs/Pose odom_delta       # T_{prev_submap <- this_submap} from local odometry (identity for submap_id=0)

bool has_intra_loop                 # true if local PGO closed a loop targeting an earlier submap
uint32 intra_loop_target_submap     # target submap_id in same robot
geometry_msgs/Pose intra_loop_delta # T_{target_submap <- this_submap} from local PGO loop closure

float32[3] bbox_min_local           # axis-aligned bounding box min in submap_origin frame
float32[3] bbox_max_local           # axis-aligned bounding box max in submap_origin frame

sensor_msgs/PointCloud2 cloud        # immutable downsampled 3D cloud in submap_origin frame
sensor_msgs/PointCloud2 ground_cloud # immutable downsampled ground cloud in submap_origin frame
