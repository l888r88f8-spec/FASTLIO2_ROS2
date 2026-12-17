from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = ParameterValue(LaunchConfiguration('use_sim'), value_type=bool)
    config_file = LaunchConfiguration('config_file')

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

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim',
            default_value=EnvironmentVariable('USE_SIM_TIME', default_value='false'),
            description='Use simulation clock if true.',
        ),
        DeclareLaunchArgument(
            'config_file',
            default_value=PathJoinSubstitution([
                FindPackageShare('pgo'), 'config', 'coop_map_merger.yaml',
            ]),
            description='Path to coop_map_merger YAML configuration.',
        ),
        Node(
            package='pgo',
            executable='coop_map_merger_node',
            name='coop_map_merger',
            output='screen',
            additional_env={
                'FASTRTPS_DEFAULT_PROFILES_FILE': fastdds_profile,
                'CYCLONEDDS_URI': cyclonedds_uri,
            },
            parameters=[
                config_file,
                {'use_sim_time': use_sim_time},
            ],
        ),
    ])
