from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent
from launch.events import Shutdown
from launch.substitutions import (
    EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution, PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot = LaunchConfiguration('robot')
    use_namespace = LaunchConfiguration('use_namespace')
    enable_fault_injector = LaunchConfiguration('enable_fault_injector')
    lio_config = ParameterValue(LaunchConfiguration('lio_config'), value_type=str)
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)
    fastdds_profile = EnvironmentVariable(
        'FASTRTPS_DEFAULT_PROFILES_FILE',
        default_value=PathJoinSubstitution([
            FindPackageShare('localizer'), 'config', 'fastdds_shm_profile.xml',
        ]),
    )
    cyclonedds_uri = EnvironmentVariable(
        'CYCLONEDDS_URI',
        default_value=['file://', PathJoinSubstitution([
            FindPackageShare('localizer'), 'config', 'cyclonedds.xml',
        ])],
    )
    node_namespace = PythonExpression([
        "'", robot, "/localization' if '", use_namespace, "' == 'true' else 'fastlio2_localization'",
    ])
    global_map_topic = PythonExpression([
        "'global_map' if '", use_namespace, "' == 'true' else '/localization/global_map'",
    ])
    current_lidar_topic = PythonExpression([
        "'current_lidar' if '", use_namespace, "' == 'true' else '/localization/current_lidar'",
    ])
    odometry_topic = PythonExpression([
        "('odometry_raw' if '", enable_fault_injector, "' == 'true' else 'odometry') if '",
        use_namespace, "' == 'true' else '/localization/odometry'",
    ])
    lidar_input_topic = PythonExpression([
        "'/", robot, "/lidar/points_injected' if '", enable_fault_injector,
        "' == 'true' else '/", robot, "/lidar/points'",
    ])
    initial_pose_topic = PythonExpression([
        "'/", robot, "/initialpose' if '", use_namespace, "' == 'true' else '/initialpose'",
    ])
    return LaunchDescription([
        DeclareLaunchArgument('map_path', description='Path to GlobalMap.pcd'),
        DeclareLaunchArgument('robot', default_value='diff_drive', choices=['ackermann', 'diff_drive']),
        DeclareLaunchArgument(
            'use_namespace',
            default_value='false',
            choices=['false', 'true'],
            description='Isolate localization nodes and topics under /{robot}/localization',
        ),
        DeclareLaunchArgument(
            'enable_fault_injector',
            default_value='false',
            choices=['false', 'true'],
            description='Route LiDAR input via /{robot}/lidar/points_injected and odometry via odometry_raw.',
        ),
        DeclareLaunchArgument('lio_config', default_value=PathJoinSubstitution([
            FindPackageShare('fastlio2'), 'config', PythonExpression([
                "'hesai_diff_drive.yaml' if '", robot, "' == 'diff_drive' else 'hesai.yaml'",
            ]),
        ])),
        DeclareLaunchArgument('base_frame', default_value=[robot, '/base_link']),
        DeclareLaunchArgument('lidar_frame', default_value=[robot, '/lidar_link']),
        DeclareLaunchArgument('odom_frame', default_value='',
                              description='Existing odometry TF parent of base_frame, if published'),
        DeclareLaunchArgument('use_sim', default_value=EnvironmentVariable('USE_SIM_TIME', default_value='false')),
        Node(
            package='fastlio2', executable='lio_node', namespace=node_namespace,
            on_exit=[EmitEvent(event=Shutdown(reason='FAST-LIO2 odometry exited'))],
            output='screen',
            additional_env={
                'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile,
                'CYCLONEDDS_URI': cyclonedds_uri,
                'OMP_WAIT_POLICY': 'PASSIVE',
                'GOMP_SPINCOUNT': '0',
            },
            parameters=[{
                'config_path': lio_config,
                'use_sim_time': use_sim_time,
                'publish_tf': False,
            }],
            remappings=[
                (['/', robot, '/lidar/points'], lidar_input_topic),
            ],
        ),
        Node(
            package='localizer', executable='hesai_localizer_node', namespace=node_namespace,
            on_exit=[EmitEvent(event=Shutdown(reason='FAST-LIO2 localizer exited'))],
            output='screen',
            additional_env={
                'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile,
                'CYCLONEDDS_URI': cyclonedds_uri,
            },
            parameters=[
                PathJoinSubstitution([FindPackageShare('localizer'), 'config', 'hesai_localization.yaml']),
                {
                    'lio_config_path': lio_config,
                    'map_path': ParameterValue(LaunchConfiguration('map_path'), value_type=str),
                    'base_frame': ParameterValue(LaunchConfiguration('base_frame'), value_type=str),
                    'lidar_frame': ParameterValue(LaunchConfiguration('lidar_frame'), value_type=str),
                    'odom_frame': ParameterValue(LaunchConfiguration('odom_frame'), value_type=str),
                    'initial_pose_topic': ParameterValue(initial_pose_topic, value_type=str),
                    'use_sim_time': use_sim_time,
                },
            ],
            remappings=[
                ('global_map', global_map_topic),
                ('current_lidar', current_lidar_topic),
                ('odometry', odometry_topic),
            ],
        ),
    ])
