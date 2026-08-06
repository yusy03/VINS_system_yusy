import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, Shutdown
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import PythonExpression
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    dataset_dir_arg = DeclareLaunchArgument(
        'dataset_dir',
        default_value=os.path.expanduser('~/datasets/KITTI/odometry/dataset'),
        description='KITTI odometry dataset directory with sequences/ and poses/.',
    )
    sequence_path_arg = DeclareLaunchArgument(
        'sequence_path',
        default_value=os.path.expanduser('~/ros2_ws/results/kitti_seq00_short_0200'),
        description='Optional direct KITTI sequence directory. Empty uses dataset_dir/sequences/<sequence>.',
    )
    sequence_arg = DeclareLaunchArgument(
        'sequence',
        default_value='00',
        description='KITTI odometry sequence id.',
    )
    rate_arg = DeclareLaunchArgument(
        'rate_hz',
        default_value='10.0',
        description='KITTI playback rate in Hz.',
    )
    start_index_arg = DeclareLaunchArgument(
        'start_index',
        default_value='0',
        description='First KITTI frame index to publish.',
    )
    end_index_arg = DeclareLaunchArgument(
        'end_index',
        default_value='-1',
        description='Last KITTI frame index to publish; -1 means end of sequence.',
    )
    loop_arg = DeclareLaunchArgument(
        'loop',
        default_value='false',
        description='Loop KITTI sequence playback.',
    )
    shutdown_on_sequence_end_arg = DeclareLaunchArgument(
        'shutdown_on_sequence_end',
        default_value='false',
        description='Exit the launch after non-looping playback completes.',
    )
    publish_ground_truth_arg = DeclareLaunchArgument(
        'publish_ground_truth',
        default_value='true',
        description='Publish dataset ground truth and enable GT-dependent evaluation nodes.',
    )
    playback_start_delay_arg = DeclareLaunchArgument(
        'playback_start_delay_sec',
        default_value='8.0',
        description='Delay KITTI image playback so RViz and SLAM nodes can subscribe.',
    )
    metrics_csv_path_arg = DeclareLaunchArgument(
        'metrics_csv_path',
        default_value=os.path.expanduser('~/ros2_ws/results/deep_vo_kitti_seq00/metrics.csv'),
        description='Metrics CSV output path.',
    )
    vo_translation_scale_arg = DeclareLaunchArgument(
        'vo_translation_scale',
        default_value='1.0',
        description='Scale only the deep VO relative translation for dataset calibration/tuning.',
    )
    camera_fx_arg = DeclareLaunchArgument(
        'camera_fx',
        default_value='718.856',
        description='Rectified stereo focal length fx in pixels.',
    )
    camera_fy_arg = DeclareLaunchArgument(
        'camera_fy',
        default_value='718.856',
        description='Rectified stereo focal length fy in pixels.',
    )
    camera_cx_arg = DeclareLaunchArgument(
        'camera_cx',
        default_value='607.1928',
        description='Rectified stereo principal point cx in pixels.',
    )
    camera_cy_arg = DeclareLaunchArgument(
        'camera_cy',
        default_value='185.2157',
        description='Rectified stereo principal point cy in pixels.',
    )
    camera_baseline_arg = DeclareLaunchArgument(
        'camera_baseline',
        default_value='0.5371657',
        description='Rectified stereo baseline in meters.',
    )
    superpoint_max_keypoints_arg = DeclareLaunchArgument(
        'superpoint_max_keypoints',
        default_value='1024',
        description='Maximum SuperPoint keypoints extracted per image.',
    )
    clahe_enable_arg = DeclareLaunchArgument(
        'clahe_enable',
        default_value='false',
        description='Apply CLAHE contrast enhancement before learned feature extraction.',
    )
    clahe_clip_limit_arg = DeclareLaunchArgument(
        'clahe_clip_limit',
        default_value='2.0',
        description='CLAHE contrast clip limit.',
    )
    clahe_grid_size_arg = DeclareLaunchArgument(
        'clahe_grid_size',
        default_value='8',
        description='CLAHE square tile-grid size.',
    )
    publish_match_image_arg = DeclareLaunchArgument(
        'publish_match_image',
        default_value='true',
        description='Publish stereo match debug image.',
    )
    vo_min_inliers_arg = DeclareLaunchArgument(
        'vo_min_inliers',
        default_value='20',
        description='Minimum PnP inliers required to accept a deep VO update.',
    )
    vo_pnp_reprojection_error_px_arg = DeclareLaunchArgument(
        'vo_pnp_reprojection_error_px',
        default_value='2.0',
        description='PnP RANSAC reprojection threshold in pixels for deep VO.',
    )
    triangulation_min_disparity_arg = DeclareLaunchArgument(
        'triangulation_min_disparity',
        default_value='1.0',
        description='Minimum stereo disparity used for triangulated VO points.',
    )
    triangulation_max_epipolar_error_arg = DeclareLaunchArgument(
        'triangulation_max_epipolar_error',
        default_value='1.5',
        description='Maximum vertical stereo epipolar error in pixels.',
    )
    triangulation_min_depth_arg = DeclareLaunchArgument(
        'triangulation_min_depth',
        default_value='0.2',
        description='Minimum triangulated depth in meters for PnP points.',
    )
    triangulation_max_depth_arg = DeclareLaunchArgument(
        'triangulation_max_depth',
        default_value='80.0',
        description='Maximum triangulated depth in meters for PnP points; <=0 disables the upper bound.',
    )
    motion_ba_min_inliers_arg = DeclareLaunchArgument(
        'motion_ba_min_inliers',
        default_value='20',
        description='Minimum inliers required before motion-only BA refinement.',
    )
    motion_ba_enable_arg = DeclareLaunchArgument(
        'motion_ba_enable',
        default_value='true',
        description='Enable motion-only bundle adjustment.',
    )
    sliding_window_ba_enable_arg = DeclareLaunchArgument(
        'sliding_window_ba_enable',
        default_value='true',
        description='Enable sliding-window bundle adjustment.',
    )
    sliding_window_ba_joint_enable_arg = DeclareLaunchArgument(
        'sliding_window_ba_joint_enable',
        default_value='false',
        description='Jointly optimize window poses and landmarks instead of only the current pose.',
    )
    sliding_window_ba_joint_max_landmarks_arg = DeclareLaunchArgument(
        'sliding_window_ba_joint_max_landmarks',
        default_value='80',
        description='Maximum landmarks included in joint sliding-window BA.',
    )
    sliding_window_ba_joint_interval_arg = DeclareLaunchArgument(
        'sliding_window_ba_joint_interval_frames',
        default_value='5',
        description='Frame interval between joint sliding-window BA attempts.',
    )
    sliding_window_ba_min_improvement_px_arg = DeclareLaunchArgument(
        'sliding_window_ba_min_improvement_px',
        default_value='0.05',
        description='Minimum absolute reprojection-error improvement required to accept BA.',
    )
    sliding_window_ba_min_improvement_ratio_arg = DeclareLaunchArgument(
        'sliding_window_ba_min_improvement_ratio',
        default_value='0.03',
        description='Minimum relative reprojection-error improvement required to accept BA.',
    )
    sliding_window_ba_max_correction_m_arg = DeclareLaunchArgument(
        'sliding_window_ba_max_correction_m',
        default_value='1.0',
        description='Maximum accepted BA translation correction in meters.',
    )
    sliding_window_ba_max_correction_deg_arg = DeclareLaunchArgument(
        'sliding_window_ba_max_correction_deg',
        default_value='8.0',
        description='Maximum accepted BA rotation correction in degrees.',
    )
    loop_closure_enable_arg = DeclareLaunchArgument(
        'loop_closure_enable',
        default_value='true',
        description='Enable keyframe place recognition and geometric loop verification.',
    )
    pose_graph_enable_arg = DeclareLaunchArgument(
        'pose_graph_enable',
        default_value='true',
        description='Enable global pose graph optimization.',
    )
    pose_graph_output_smoothing_enable_arg = DeclareLaunchArgument(
        'pose_graph_output_smoothing_enable',
        default_value='true',
        description='Smooth accepted global pose graph corrections at the output.',
    )
    mapping_enable_arg = DeclareLaunchArgument(
        'mapping_enable',
        default_value='true',
        description='Enable keyframe map construction required by loop closure.',
    )
    use_keyframe_references_arg = DeclareLaunchArgument(
        'use_keyframe_references',
        default_value='false',
        description='Use recent keyframes as additional PnP references for deep VO tracking. Experimental; disabled by default for stability.',
    )
    recent_keyframes_arg = DeclareLaunchArgument(
        'recent_keyframes',
        default_value='5',
        description='Number of recent keyframes to test as PnP tracking references.',
    )
    min_keyframe_reference_inliers_arg = DeclareLaunchArgument(
        'min_keyframe_reference_inliers',
        default_value='80',
        description='Minimum PnP inliers required to accept a keyframe reference.',
    )
    keyframe_consistency_check_arg = DeclareLaunchArgument(
        'keyframe_consistency_check',
        default_value='true',
        description='Only accept keyframe references consistent with previous-frame PnP.',
    )
    keyframe_max_translation_diff_arg = DeclareLaunchArgument(
        'keyframe_max_translation_diff',
        default_value='0.75',
        description='Maximum translation disagreement between previous-frame and keyframe PnP.',
    )
    keyframe_max_rotation_diff_arg = DeclareLaunchArgument(
        'keyframe_max_rotation_diff_deg',
        default_value='8.0',
        description='Maximum rotation disagreement between previous-frame and keyframe PnP.',
    )
    keyframe_min_inlier_ratio_arg = DeclareLaunchArgument(
        'keyframe_min_inlier_ratio',
        default_value='1.15',
        description='Keyframe reference must beat previous-frame inliers by this ratio unless reprojection error is clearly better.',
    )
    vo_straight_filter_arg = DeclareLaunchArgument(
        'vo_straight_filter',
        default_value='false',
        description='Dampen tiny yaw/lateral jitter during mostly straight deep VO motion.',
    )
    vo_straight_yaw_deadband_arg = DeclareLaunchArgument(
        'vo_straight_yaw_deadband_deg',
        default_value='0.7',
        description='Yaw deadband in degrees for the straight-motion filter.',
    )
    vo_straight_lateral_deadband_arg = DeclareLaunchArgument(
        'vo_straight_lateral_deadband',
        default_value='0.08',
        description='Maximum lateral translation fraction for straight-motion filtering.',
    )
    vo_straight_damping_arg = DeclareLaunchArgument(
        'vo_straight_damping',
        default_value='0.0',
        description='Damping applied to tiny yaw/lateral jitter; 0 suppresses, 1 leaves unchanged.',
    )
    vo_max_translation_arg = DeclareLaunchArgument(
        'vo_max_translation_per_frame',
        default_value='2.0',
        description='Reject deep VO updates whose relative translation exceeds this many meters.',
    )
    vo_max_velocity_arg = DeclareLaunchArgument(
        'vo_max_velocity_mps',
        default_value='30.0',
        description='Reject deep VO updates whose frame-to-frame velocity exceeds this value.',
    )
    vo_max_direction_change_arg = DeclareLaunchArgument(
        'vo_max_direction_change_deg',
        default_value='45.0',
        description='Reject deep VO updates with a large change in translation direction.',
    )
    vo_require_forward_motion_arg = DeclareLaunchArgument(
        'vo_require_forward_motion',
        default_value='true',
        description='Require predominantly forward VO motion; disable for aerial datasets.',
    )
    vo_translation_gate_nominal_dt_arg = DeclareLaunchArgument(
        'vo_translation_gate_nominal_dt',
        default_value='0.1',
        description='Nominal frame interval used to scale the translation gate after skipped frames.',
    )
    launch_rviz_arg = DeclareLaunchArgument(
        'launch_rviz',
        default_value='true',
        description='Start RViz2 with the stereo SLAM layout.',
    )
    rviz_config_path_arg = DeclareLaunchArgument(
        'rviz_config_path',
        default_value=os.path.join(
            get_package_share_directory('superpoint_slam'),
            'rviz', 'superpoint_slam.rviz',
        ),
        description='RViz configuration file.',
    )
    publish_orbslam3_arg = DeclareLaunchArgument(
        'publish_orbslam3',
        default_value='false',
        description='Publish a saved ORB-SLAM3 KITTI trajectory for RViz comparison.',
    )
    publish_orbslam3_live_arg = DeclareLaunchArgument(
        'publish_orbslam3_live',
        default_value='false',
        description='Run ORB-SLAM3 online from stereo ROS image topics.',
    )
    run_vins_fusion_arg = DeclareLaunchArgument(
        'run_vins_fusion',
        default_value='false',
        description='Run VINS-Fusion ROS2 stereo VO baseline from the same KITTI image topics.',
    )
    run_vins_loop_fusion_arg = DeclareLaunchArgument(
        'run_vins_loop_fusion',
        default_value='false',
        description='Run the original VINS loop_fusion node with the live VINS estimator.',
    )
    vins_use_external_features_arg = DeclareLaunchArgument(
        'vins_use_external_features',
        default_value='false',
        description='Feed SuperPoint/LightGlue tracks to the original VINS estimator.',
    )
    vins_external_feature_max_count_arg = DeclareLaunchArgument(
        'vins_external_feature_max_count',
        default_value='150',
        description='Maximum persistent deep tracks supplied to the VINS estimator.',
    )
    vins_external_feature_ransac_px_arg = DeclareLaunchArgument(
        'vins_external_feature_ransac_px',
        default_value='1.5',
        description='Fundamental-matrix RANSAC threshold for external temporal tracks.',
    )
    vins_external_feature_stereo_priority_arg = DeclareLaunchArgument(
        'vins_external_feature_stereo_priority',
        default_value='false',
        description='Prioritize external VINS tracks with valid stereo depth.',
    )
    vins_external_feature_require_stereo_arg = DeclareLaunchArgument(
        'vins_external_feature_require_stereo',
        default_value='false',
        description='Publish only external VINS tracks with validated stereo depth.',
    )
    vins_external_feature_min_stereo_count_arg = DeclareLaunchArgument(
        'vins_external_feature_min_stereo_count',
        default_value='0',
        description='Reject an external-feature frame below this valid stereo-track count.',
    )
    vins_external_feature_max_new_ratio_arg = DeclareLaunchArgument(
        'vins_external_feature_max_new_ratio',
        default_value='1.0',
        description='Maximum fraction of newly-created external VINS tracks per frame.',
    )
    vins_external_feature_min_tracked_ratio_arg = DeclareLaunchArgument(
        'vins_external_feature_min_tracked_ratio',
        default_value='0.0',
        description='Reject external-feature frames with too few persistent tracks.',
    )
    vins_external_feature_max_track_displacement_px_arg = DeclareLaunchArgument(
        'vins_external_feature_max_track_displacement_px',
        default_value='0.0',
        description='Reject temporal external tracks with larger pixel displacement; 0 disables.',
    )
    vins_external_feature_max_velocity_arg = DeclareLaunchArgument(
        'vins_external_feature_max_velocity',
        default_value='0.0',
        description='Reject temporal external tracks with larger normalized velocity; 0 disables.',
    )
    vins_external_feature_grid_rows_arg = DeclareLaunchArgument(
        'vins_external_feature_grid_rows',
        default_value='1',
        description='Image-grid rows used to spatially distribute external VINS tracks.',
    )
    vins_external_feature_grid_cols_arg = DeclareLaunchArgument(
        'vins_external_feature_grid_cols',
        default_value='1',
        description='Image-grid columns used to spatially distribute external VINS tracks.',
    )
    vins_external_feature_frontend_only_arg = DeclareLaunchArgument(
        'vins_external_feature_frontend_only',
        default_value='false',
        description='Publish learned tracks to VINS without also running the custom PnP backend.',
    )
    publish_vins_fusion_file_arg = DeclareLaunchArgument(
        'publish_vins_fusion_file',
        default_value='true',
        description='Publish a saved VINS-Fusion KITTI trajectory for RViz comparison.',
    )
    vins_config_path_arg = DeclareLaunchArgument(
        'vins_config_path',
        default_value=os.path.expanduser(
            '~/ros2_ws/src/VINS-Fusion-ROS2/config/kitti_odom/kitti_config00-02_ros2_ws.yaml'
        ),
        description='VINS-Fusion ROS2 config YAML.',
    )
    vins_trajectory_path_arg = DeclareLaunchArgument(
        'vins_trajectory_path',
        default_value=os.path.expanduser(
            '~/ros2_ws/results/vins_fusion_ros2_kitti_seq00/vio.txt'
        ),
        description='Saved KITTI-format VINS-Fusion trajectory file.',
    )
    vins_alignment_flip_lateral_arg = DeclareLaunchArgument(
        'vins_alignment_flip_lateral',
        default_value='false',
        description='Mirror VINS-Fusion aligned path laterally for visualization debugging.',
    )
    vins_path_output_topic_arg = DeclareLaunchArgument(
        'vins_path_output_topic',
        default_value='/vins_estimator/path',
        description='Output topic used for the live VINS path.',
    )
    orbslam3_trajectory_path_arg = DeclareLaunchArgument(
        'orbslam3_trajectory_path',
        default_value=os.path.expanduser(
            '~/ros2_ws/results/orbslam3_kitti_seq00/CameraTrajectory_seq00.txt'
        ),
        description='KITTI-format ORB-SLAM3 trajectory file.',
    )
    orbslam3_vocabulary_path_arg = DeclareLaunchArgument(
        'orbslam3_vocabulary_path',
        default_value=os.path.expanduser('~/ros2_ws/src/ORB_SLAM3/Vocabulary/ORBvoc.txt'),
        description='ORB-SLAM3 vocabulary file for live tracking.',
    )
    orbslam3_settings_path_arg = DeclareLaunchArgument(
        'orbslam3_settings_path',
        default_value=os.path.expanduser('~/ros2_ws/src/ORB_SLAM3/Examples/Stereo/KITTI00-02.yaml'),
        description='ORB-SLAM3 stereo settings YAML for live tracking.',
    )

    config_file = os.path.join(
        get_package_share_directory('superpoint_slam'),
        'config',
        'kitti_stereo_tensor_params.yaml',
    )

    kitti_publisher = Node(
        package='superpoint_slam',
        executable='kitti_stereo_publisher',
        name='kitti_stereo_publisher',
        output='screen',
        parameters=[{
            'dataset_dir': ParameterValue(LaunchConfiguration('dataset_dir'), value_type=str),
            'sequence_path': ParameterValue(LaunchConfiguration('sequence_path'), value_type=str),
            'sequence': ParameterValue(LaunchConfiguration('sequence'), value_type=str),
            'rate_hz': ParameterValue(LaunchConfiguration('rate_hz'), value_type=float),
            'start_index': ParameterValue(LaunchConfiguration('start_index'), value_type=int),
            'end_index': ParameterValue(LaunchConfiguration('end_index'), value_type=int),
            'loop': ParameterValue(LaunchConfiguration('loop'), value_type=bool),
            'shutdown_on_sequence_finished': ParameterValue(
                LaunchConfiguration('shutdown_on_sequence_end'), value_type=bool
            ),
            'publish_ground_truth': ParameterValue(
                LaunchConfiguration('publish_ground_truth'), value_type=bool
            ),
            'timestamps.use_kitti_times': True,
            'start_delay_sec': ParameterValue(
                LaunchConfiguration('playback_start_delay_sec'),
                value_type=float,
            ),
            'frames.world': 'world',
        }],
    )

    stereo_pipeline_node = Node(
        package='superpoint_slam',
        executable='stereo_tensor_pipeline',
        name='stereo_tensor_pipeline',
        output='screen',
        parameters=[
            config_file,
            {
                'metrics.csv_path': ParameterValue(
                    LaunchConfiguration('metrics_csv_path'),
                    value_type=str,
                ),
                'vo.translation_scale': ParameterValue(
                    LaunchConfiguration('vo_translation_scale'),
                    value_type=float,
                ),
                'fx': ParameterValue(LaunchConfiguration('camera_fx'), value_type=float),
                'fy': ParameterValue(LaunchConfiguration('camera_fy'), value_type=float),
                'cx': ParameterValue(LaunchConfiguration('camera_cx'), value_type=float),
                'cy': ParameterValue(LaunchConfiguration('camera_cy'), value_type=float),
                'baseline': ParameterValue(
                    LaunchConfiguration('camera_baseline'),
                    value_type=float,
                ),
                'superpoint.max_keypoints': ParameterValue(
                    LaunchConfiguration('superpoint_max_keypoints'),
                    value_type=int,
                ),
                'preprocessing.clahe_enable': ParameterValue(
                    LaunchConfiguration('clahe_enable'),
                    value_type=bool,
                ),
                'preprocessing.clahe_clip_limit': ParameterValue(
                    LaunchConfiguration('clahe_clip_limit'),
                    value_type=float,
                ),
                'preprocessing.clahe_grid_size': ParameterValue(
                    LaunchConfiguration('clahe_grid_size'),
                    value_type=int,
                ),
                'visualization.publish_match_image': ParameterValue(
                    LaunchConfiguration('publish_match_image'),
                    value_type=bool,
                ),
                'vio.min_inliers_for_update': ParameterValue(
                    LaunchConfiguration('vo_min_inliers'),
                    value_type=int,
                ),
                'vo.pnp_reprojection_error_px': ParameterValue(
                    LaunchConfiguration('vo_pnp_reprojection_error_px'),
                    value_type=float,
                ),
                'triangulation.min_disparity': ParameterValue(
                    LaunchConfiguration('triangulation_min_disparity'),
                    value_type=float,
                ),
                'triangulation.max_epipolar_error': ParameterValue(
                    LaunchConfiguration('triangulation_max_epipolar_error'),
                    value_type=float,
                ),
                'triangulation.min_depth_m': ParameterValue(
                    LaunchConfiguration('triangulation_min_depth'),
                    value_type=float,
                ),
                'triangulation.max_depth_m': ParameterValue(
                    LaunchConfiguration('triangulation_max_depth'),
                    value_type=float,
                ),
                'motion_ba.min_inliers': ParameterValue(
                    LaunchConfiguration('motion_ba_min_inliers'),
                    value_type=int,
                ),
                'motion_ba.enable': ParameterValue(
                    LaunchConfiguration('motion_ba_enable'),
                    value_type=bool,
                ),
                'sliding_window_ba.enable': ParameterValue(
                    LaunchConfiguration('sliding_window_ba_enable'),
                    value_type=bool,
                ),
                'sliding_window_ba.joint_optimize_landmarks': ParameterValue(
                    LaunchConfiguration('sliding_window_ba_joint_enable'),
                    value_type=bool,
                ),
                'sliding_window_ba.joint_max_landmarks': ParameterValue(
                    LaunchConfiguration('sliding_window_ba_joint_max_landmarks'),
                    value_type=int,
                ),
                'sliding_window_ba.joint_interval_frames': ParameterValue(
                    LaunchConfiguration('sliding_window_ba_joint_interval_frames'),
                    value_type=int,
                ),
                'sliding_window_ba.min_error_improvement_px': ParameterValue(
                    LaunchConfiguration('sliding_window_ba_min_improvement_px'),
                    value_type=float,
                ),
                'sliding_window_ba.min_error_improvement_ratio': ParameterValue(
                    LaunchConfiguration('sliding_window_ba_min_improvement_ratio'),
                    value_type=float,
                ),
                'sliding_window_ba.max_correction_m': ParameterValue(
                    LaunchConfiguration('sliding_window_ba_max_correction_m'),
                    value_type=float,
                ),
                'sliding_window_ba.max_correction_deg': ParameterValue(
                    LaunchConfiguration('sliding_window_ba_max_correction_deg'),
                    value_type=float,
                ),
                'loop_closure.enable': ParameterValue(
                    LaunchConfiguration('loop_closure_enable'),
                    value_type=bool,
                ),
                'pose_graph.enable': ParameterValue(
                    LaunchConfiguration('pose_graph_enable'),
                    value_type=bool,
                ),
                'pose_graph.output_smoothing_enable': ParameterValue(
                    LaunchConfiguration('pose_graph_output_smoothing_enable'),
                    value_type=bool,
                ),
                'mapping.enable': ParameterValue(
                    LaunchConfiguration('mapping_enable'),
                    value_type=bool,
                ),
                'vins_external_features.enable': ParameterValue(
                    LaunchConfiguration('vins_use_external_features'),
                    value_type=bool,
                ),
                'vins_external_features.max_count': ParameterValue(
                    LaunchConfiguration('vins_external_feature_max_count'),
                    value_type=int,
                ),
                'vins_external_features.temporal_ransac_threshold_px': ParameterValue(
                    LaunchConfiguration('vins_external_feature_ransac_px'),
                    value_type=float,
                ),
                'vins_external_features.stereo_priority': ParameterValue(
                    LaunchConfiguration('vins_external_feature_stereo_priority'),
                    value_type=bool,
                ),
                'vins_external_features.require_stereo': ParameterValue(
                    LaunchConfiguration('vins_external_feature_require_stereo'),
                    value_type=bool,
                ),
                'vins_external_features.min_stereo_count': ParameterValue(
                    LaunchConfiguration('vins_external_feature_min_stereo_count'),
                    value_type=int,
                ),
                'vins_external_features.max_new_ratio': ParameterValue(
                    LaunchConfiguration('vins_external_feature_max_new_ratio'),
                    value_type=float,
                ),
                'vins_external_features.min_tracked_ratio': ParameterValue(
                    LaunchConfiguration('vins_external_feature_min_tracked_ratio'),
                    value_type=float,
                ),
                'vins_external_features.max_track_displacement_px': ParameterValue(
                    LaunchConfiguration('vins_external_feature_max_track_displacement_px'),
                    value_type=float,
                ),
                'vins_external_features.max_normalized_velocity': ParameterValue(
                    LaunchConfiguration('vins_external_feature_max_velocity'),
                    value_type=float,
                ),
                'vins_external_features.grid_rows': ParameterValue(
                    LaunchConfiguration('vins_external_feature_grid_rows'),
                    value_type=int,
                ),
                'vins_external_features.grid_cols': ParameterValue(
                    LaunchConfiguration('vins_external_feature_grid_cols'),
                    value_type=int,
                ),
                'vins_external_features.frontend_only': ParameterValue(
                    LaunchConfiguration('vins_external_feature_frontend_only'),
                    value_type=bool,
                ),
                'tracking.use_keyframe_references': ParameterValue(
                    LaunchConfiguration('use_keyframe_references'),
                    value_type=bool,
                ),
                'tracking.recent_keyframes': ParameterValue(
                    LaunchConfiguration('recent_keyframes'),
                    value_type=int,
                ),
                'tracking.min_keyframe_reference_inliers': ParameterValue(
                    LaunchConfiguration('min_keyframe_reference_inliers'),
                    value_type=int,
                ),
                'tracking.keyframe_consistency_check': ParameterValue(
                    LaunchConfiguration('keyframe_consistency_check'),
                    value_type=bool,
                ),
                'tracking.keyframe_max_translation_diff_m': ParameterValue(
                    LaunchConfiguration('keyframe_max_translation_diff'),
                    value_type=float,
                ),
                'tracking.keyframe_max_rotation_diff_deg': ParameterValue(
                    LaunchConfiguration('keyframe_max_rotation_diff_deg'),
                    value_type=float,
                ),
                'tracking.keyframe_min_inlier_ratio': ParameterValue(
                    LaunchConfiguration('keyframe_min_inlier_ratio'),
                    value_type=float,
                ),
                'vo.straight_motion_filter_enable': ParameterValue(
                    LaunchConfiguration('vo_straight_filter'),
                    value_type=bool,
                ),
                'vo.straight_motion_yaw_deadband_deg': ParameterValue(
                    LaunchConfiguration('vo_straight_yaw_deadband_deg'),
                    value_type=float,
                ),
                'vo.straight_motion_lateral_fraction_deadband': ParameterValue(
                    LaunchConfiguration('vo_straight_lateral_deadband'),
                    value_type=float,
                ),
                'vo.straight_motion_damping': ParameterValue(
                    LaunchConfiguration('vo_straight_damping'),
                    value_type=float,
                ),
                'vo.max_translation_per_frame_m': ParameterValue(
                    LaunchConfiguration('vo_max_translation_per_frame'),
                    value_type=float,
                ),
                'vo.max_velocity_mps': ParameterValue(
                    LaunchConfiguration('vo_max_velocity_mps'),
                    value_type=float,
                ),
                'vo.max_direction_change_deg': ParameterValue(
                    LaunchConfiguration('vo_max_direction_change_deg'),
                    value_type=float,
                ),
                'vo.require_forward_motion': ParameterValue(
                    LaunchConfiguration('vo_require_forward_motion'),
                    value_type=bool,
                ),
                'vo.translation_gate_nominal_dt_sec': ParameterValue(
                    LaunchConfiguration('vo_translation_gate_nominal_dt'),
                    value_type=float,
                ),
            },
        ],
    )

    orbslam3_trajectory_node = Node(
        package='superpoint_slam',
        executable='kitti_trajectory_publisher',
        name='orbslam3_trajectory_publisher',
        output='screen',
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('publish_orbslam3'), "' == 'true' and ",
            "'", LaunchConfiguration('publish_orbslam3_live'), "' == 'false'",
        ])),
        parameters=[{
            'trajectory_path': ParameterValue(
                LaunchConfiguration('orbslam3_trajectory_path'),
                value_type=str,
            ),
            'topics.path': '/orbslam3/trajectory',
            'topics.odometry': '/orbslam3/odometry',
            'frames.world': 'world',
            'frames.child': 'orbslam3_camera',
            'convert_optical_to_ros': True,
        }],
    )

    orbslam3_live_node = Node(
        package='orbslam3_ros2_bridge',
        executable='orbslam3_stereo_node',
        name='orbslam3_live_stereo',
        output='screen',
        condition=IfCondition(LaunchConfiguration('publish_orbslam3_live')),
        parameters=[{
            'vocabulary_path': ParameterValue(
                LaunchConfiguration('orbslam3_vocabulary_path'),
                value_type=str,
            ),
            'settings_path': ParameterValue(
                LaunchConfiguration('orbslam3_settings_path'),
                value_type=str,
            ),
            'topics.left_image': '/left/image_rect',
            'topics.right_image': '/right/image_rect',
            'topics.trajectory': '/orbslam3/trajectory',
            'topics.odometry': '/orbslam3/odometry',
            'frames.world': 'world',
            'frames.child': 'orbslam3_camera',
            'convert_optical_to_ros': True,
            'use_viewer': False,
            'publish_tf': True,
            'tracking.publish_recently_lost': False,
            'pose.reject_jumps': True,
            'pose.max_jump_m': 5.0,
            'pose.reject_origin_reinitialization': True,
            'pose.origin_reinit_radius_m': 0.75,
        }],
    )

    vins_fusion_node = Node(
        package='vins',
        executable='vins_node',
        name='vins_estimator',
        output='screen',
        condition=IfCondition(LaunchConfiguration('run_vins_fusion')),
        arguments=[LaunchConfiguration('vins_config_path')],
        parameters=[{
            'use_external_features': ParameterValue(
                LaunchConfiguration('vins_use_external_features'),
                value_type=bool,
            ),
            'external_feature_topic': '/feature_tracker/feature',
        }],
        remappings=[
            ('imu_propagate', '/vins_estimator/imu_propagate'),
            ('path', LaunchConfiguration('vins_path_output_topic')),
            ('odometry', '/vins_estimator/odometry'),
            ('point_cloud', '/vins_estimator/point_cloud'),
            ('margin_cloud', '/vins_estimator/margin_cloud'),
            ('key_poses', '/vins_estimator/key_poses'),
            ('camera_pose', '/vins_estimator/camera_pose'),
            ('camera_pose_visual', '/vins_estimator/camera_pose_visual'),
            ('keyframe_pose', '/vins_estimator/keyframe_pose'),
            ('keyframe_point', '/vins_estimator/keyframe_point'),
            ('extrinsic', '/vins_estimator/extrinsic'),
            ('image_track', '/vins_estimator/image_track'),
        ],
    )

    vins_loop_fusion_node = Node(
        package='loop_fusion',
        executable='loop_fusion_node',
        name='loop_fusion',
        output='screen',
        prefix='stdbuf -oL -eL',
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('run_vins_fusion'), "' == 'true' and ",
            "'", LaunchConfiguration('run_vins_loop_fusion'), "' == 'true'",
        ])),
        arguments=[LaunchConfiguration('vins_config_path')],
    )

    vins_path_alignment_node = Node(
        package='superpoint_slam',
        executable='path_alignment',
        name='vins_path_alignment',
        output='screen',
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('run_vins_fusion'), "' == 'true' and ",
            "'", LaunchConfiguration('publish_ground_truth'), "' == 'true'",
        ])),
        parameters=[{
            'topics.source_path': '/vins_estimator/path',
            'topics.reference_path': '/kitti/ground_truth_path',
            'topics.aligned_path': '/vins_estimator/path_aligned',
            'alignment.min_heading_distance_m': 2.0,
            'alignment.max_step_m': 30.0,
            'alignment.flip_lateral': ParameterValue(
                LaunchConfiguration('vins_alignment_flip_lateral'),
                value_type=bool,
            ),
        }],
    )

    vins_saved_trajectory_node = Node(
        package='superpoint_slam',
        executable='kitti_trajectory_publisher',
        name='vins_fusion_saved_trajectory_publisher',
        output='screen',
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('publish_vins_fusion_file'), "' == 'true' and ",
            "'", LaunchConfiguration('run_vins_fusion'), "' == 'false'",
        ])),
        parameters=[{
            'trajectory_path': ParameterValue(
                LaunchConfiguration('vins_trajectory_path'),
                value_type=str,
            ),
            'topics.path': '/vins_estimator/path_aligned',
            'topics.odometry': '/vins_estimator/odometry',
            'frames.world': 'world',
            'frames.child': 'vins_fusion_camera',
            'convert_optical_to_ros': True,
            'visualization.clear_on_start': True,
            'rate_hz': 1.0,
        }],
    )

    trajectory_metrics_node = Node(
        package='superpoint_slam',
        executable='trajectory_metrics',
        name='trajectory_metrics',
        output='screen',
        condition=IfCondition(LaunchConfiguration('publish_ground_truth')),
        parameters=[{
            'topics.ground_truth_path': '/kitti/ground_truth_path',
            'topics.deep_path': '/camera/trajectory',
            'topics.baseline_path': '/vins_estimator/path_aligned',
            'labels.baseline': 'VINS-Fusion',
            'metrics.show_baseline': False,
            'topics.status': '/vo_compare/trajectory_metrics',
            'topics.dashboard': '/vo_compare/trajectory_metrics_dashboard',
            'metrics.max_time_diff_sec': 0.35,
            'metrics.min_pairs': 3,
            'metrics.align_mode': 'se2',
        }],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        condition=IfCondition(LaunchConfiguration('launch_rviz')),
        arguments=['-d', LaunchConfiguration('rviz_config_path')],
    )

    return LaunchDescription([
        dataset_dir_arg,
        sequence_path_arg,
        sequence_arg,
        rate_arg,
        start_index_arg,
        end_index_arg,
        loop_arg,
        publish_ground_truth_arg,
        playback_start_delay_arg,
        metrics_csv_path_arg,
        vo_translation_scale_arg,
        camera_fx_arg,
        camera_fy_arg,
        camera_cx_arg,
        camera_cy_arg,
        camera_baseline_arg,
        superpoint_max_keypoints_arg,
        clahe_enable_arg,
        clahe_clip_limit_arg,
        clahe_grid_size_arg,
        publish_match_image_arg,
        vo_min_inliers_arg,
        vo_pnp_reprojection_error_px_arg,
        triangulation_min_disparity_arg,
        triangulation_max_epipolar_error_arg,
        triangulation_min_depth_arg,
        triangulation_max_depth_arg,
        motion_ba_enable_arg,
        motion_ba_min_inliers_arg,
        sliding_window_ba_enable_arg,
        sliding_window_ba_joint_enable_arg,
        sliding_window_ba_joint_max_landmarks_arg,
        sliding_window_ba_joint_interval_arg,
        sliding_window_ba_min_improvement_px_arg,
        sliding_window_ba_min_improvement_ratio_arg,
        sliding_window_ba_max_correction_m_arg,
        sliding_window_ba_max_correction_deg_arg,
        loop_closure_enable_arg,
        pose_graph_enable_arg,
        pose_graph_output_smoothing_enable_arg,
        mapping_enable_arg,
        use_keyframe_references_arg,
        recent_keyframes_arg,
        min_keyframe_reference_inliers_arg,
        keyframe_consistency_check_arg,
        keyframe_max_translation_diff_arg,
        keyframe_max_rotation_diff_arg,
        keyframe_min_inlier_ratio_arg,
        vo_straight_filter_arg,
        vo_straight_yaw_deadband_arg,
        vo_straight_lateral_deadband_arg,
        vo_straight_damping_arg,
        vo_max_translation_arg,
        vo_max_velocity_arg,
        vo_max_direction_change_arg,
        vo_require_forward_motion_arg,
        vo_translation_gate_nominal_dt_arg,
        launch_rviz_arg,
        rviz_config_path_arg,
        publish_orbslam3_arg,
        publish_orbslam3_live_arg,
        run_vins_fusion_arg,
        run_vins_loop_fusion_arg,
        vins_use_external_features_arg,
        vins_external_feature_max_count_arg,
        vins_external_feature_ransac_px_arg,
        vins_external_feature_stereo_priority_arg,
        vins_external_feature_require_stereo_arg,
        vins_external_feature_min_stereo_count_arg,
        vins_external_feature_max_new_ratio_arg,
        vins_external_feature_min_tracked_ratio_arg,
        vins_external_feature_max_track_displacement_px_arg,
        vins_external_feature_max_velocity_arg,
        vins_external_feature_grid_rows_arg,
        vins_external_feature_grid_cols_arg,
        vins_external_feature_frontend_only_arg,
        publish_vins_fusion_file_arg,
        vins_config_path_arg,
        vins_trajectory_path_arg,
        vins_alignment_flip_lateral_arg,
        vins_path_output_topic_arg,
        orbslam3_trajectory_path_arg,
        orbslam3_vocabulary_path_arg,
        orbslam3_settings_path_arg,
        shutdown_on_sequence_end_arg,
        kitti_publisher,
        RegisterEventHandler(
            OnProcessExit(
                target_action=kitti_publisher,
                on_exit=[Shutdown(reason='Dataset playback completed')],
            )
        ),
        stereo_pipeline_node,
        orbslam3_trajectory_node,
        orbslam3_live_node,
        vins_fusion_node,
        vins_loop_fusion_node,
        vins_path_alignment_node,
        vins_saved_trajectory_node,
        trajectory_metrics_node,
        rviz_node,
    ])
