import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot = LaunchConfiguration('robot')
    enable_fault_injector = LaunchConfiguration('enable_fault_injector')
    lio_config = LaunchConfiguration('lio_config')
    pgo_config = LaunchConfiguration('pgo_config')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)

    lidar_input_topic = PythonExpression([
        "'/", robot, "/lidar/points_injected' if '", enable_fault_injector,
        "' == 'true' else '/", robot, "/lidar/points'",
    ])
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

    online_grid_actions = []
    try:
        ml_share = get_package_share_directory('multilayer_exploration')
        online_grid_launch = os.path.join(ml_share, 'launch', 'online_grid_mapping.launch.py')
        if os.path.isfile(online_grid_launch):
            online_grid_actions.append(
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(online_grid_launch),
                    condition=IfCondition(LaunchConfiguration('enable_online_grid')),
                    launch_arguments={
                        'robot': robot,
                        'use_sim': LaunchConfiguration('use_sim'),
                        'global_frame': [robot, '/map_local'],
                    }.items(),
                )
            )
    except PackageNotFoundError:
        pass

    return LaunchDescription([
        DeclareLaunchArgument('robot', default_value='ackermann', choices=['ackermann', 'diff_drive']),
        DeclareLaunchArgument('lio_config', default_value=PathJoinSubstitution([
            FindPackageShare('fastlio2'), 'config', PythonExpression([
                "'hesai_diff_drive.yaml' if '", LaunchConfiguration('robot'),
                "' == 'diff_drive' else 'hesai.yaml'",
            ]),
        ])),
        DeclareLaunchArgument('pgo_config', default_value=PathJoinSubstitution([
            FindPackageShare('pgo'), 'config', 'hesai.yaml',
        ])),
        DeclareLaunchArgument('use_sim', default_value=EnvironmentVariable('USE_SIM_TIME', default_value='false')),
        DeclareLaunchArgument('base_frame', default_value=[robot, '/base_link']),
        DeclareLaunchArgument('lidar_frame', default_value=[robot, '/lidar_link']),
        DeclareLaunchArgument('use_rviz', default_value='false'),
        DeclareLaunchArgument(
            'enable_online_grid',
            default_value='true',
            choices=['true', 'false'],
            description='Run real-time online multilayer Grid mapping alongside FAST-LIO2 + PGO.',
        ),
        DeclareLaunchArgument(
            'enable_fault_injector',
            default_value='false',
            choices=['false', 'true'],
            description='Route LiDAR input via /{robot}/lidar/points_injected for fault_injector.',
        ),
        Node(
            package='fastlio2', executable='lio_node', namespace=[robot, '/fastlio2'],
            output='screen',
            additional_env={
                'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile,
                'CYCLONEDDS_URI': cyclonedds_uri,
                'OMP_WAIT_POLICY': 'PASSIVE',
                'GOMP_SPINCOUNT': '0',
            },
            parameters=[{
                'config_path': ParameterValue(lio_config, value_type=str),
                'world_frame': ParameterValue([robot, '/odom'], value_type=str),
                'publish_tf': False,
                'use_sim_time': use_sim_time,
            }],
            remappings=[
                (['/', robot, '/lidar/points'], lidar_input_topic),
            ],
        ),
        Node(
            package='pgo', executable='pgo_node', namespace=[robot, '/pgo'],
            output='screen',
            additional_env={
                'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile,
                'CYCLONEDDS_URI': cyclonedds_uri,
            },
            parameters=[{
                'config_path': ParameterValue(pgo_config, value_type=str),
                'lio_config_path': ParameterValue(lio_config, value_type=str),
                'robot_id': ParameterValue(robot, value_type=str),
                'cloud_topic': ParameterValue(['/', robot, '/fastlio2/body_cloud'], value_type=str),
                'odom_topic': ParameterValue(['/', robot, '/fastlio2/lio_odom'], value_type=str),
                'map_frame': ParameterValue([robot, '/map_local'], value_type=str),
                'local_frame': ParameterValue([robot, '/odom'], value_type=str),
                'base_frame': ParameterValue(LaunchConfiguration('base_frame'), value_type=str),
                'lidar_frame': ParameterValue(LaunchConfiguration('lidar_frame'), value_type=str),
                'use_sim_time': use_sim_time,
            }],
        ),
        *online_grid_actions,
        Node(
            package='rviz2', executable='rviz2',
            condition=IfCondition(LaunchConfiguration('use_rviz')),
            arguments=['-d', PathJoinSubstitution([
                FindPackageShare('pgo'), 'rviz', 'pgo.rviz',
            ])],
            parameters=[{'use_sim_time': use_sim_time}],
        ),
    ])
