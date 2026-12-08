from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot = LaunchConfiguration('robot')
    lio_config = LaunchConfiguration('lio_config')
    pgo_config = LaunchConfiguration('pgo_config')
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)
    fastdds_profile = EnvironmentVariable(
        'FASTRTPS_DEFAULT_PROFILES_FILE',
        default_value=PathJoinSubstitution([
            FindPackageShare('localizer'), 'config', 'fastdds_shm_profile.xml',
        ]),
    )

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
        Node(
            package='fastlio2', executable='lio_node', namespace='fastlio2',
            output='screen',
            additional_env={'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile},
            parameters=[{
                'config_path': ParameterValue(lio_config, value_type=str),
                'use_sim_time': use_sim_time,
            }],
        ),
        Node(
            package='pgo', executable='pgo_node', namespace='pgo',
            output='screen',
            additional_env={'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile},
            parameters=[{
                'config_path': ParameterValue(pgo_config, value_type=str),
                'lio_config_path': ParameterValue(lio_config, value_type=str),
                'base_frame': ParameterValue(LaunchConfiguration('base_frame'), value_type=str),
                'lidar_frame': ParameterValue(LaunchConfiguration('lidar_frame'), value_type=str),
                'mapping_base_frame': ParameterValue([robot, '/mapping_base_link'], value_type=str),
                'mapping_lidar_frame': ParameterValue([robot, '/mapping_lidar_link'], value_type=str),
                'use_sim_time': use_sim_time,
            }],
        ),
        Node(
            package='rviz2', executable='rviz2',
            condition=IfCondition(LaunchConfiguration('use_rviz')),
            arguments=['-d', PathJoinSubstitution([
                FindPackageShare('pgo'), 'rviz', 'pgo.rviz',
            ])],
            parameters=[{'use_sim_time': use_sim_time}],
        ),
    ])
