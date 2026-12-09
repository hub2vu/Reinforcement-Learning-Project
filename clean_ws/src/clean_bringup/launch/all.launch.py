"""Drivers + driving node in one launch. ./run_clean.sh <car|sim> all [arm:=true] [max_speed_mps:=0.5] [model:=<name>]

The same as `drivers` and `drive` in two terminals; every argument of drivers.launch.py and drive.launch.py is
passed on (arm:=false by default: no motor commands).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

DRIVER_ARGUMENTS = {'arm': 'false', 'max_speed_mps': '', 'max_steer_deg': '', 'require_deadman': 'true', 'start_lidar': 'true',
                    'start_vesc': 'true', 'start_joy': 'true', 'unity_car_model': 'false'}


def generate_launch_description():
    folder = os.path.join(get_package_share_directory('clean_bringup'), 'launch')
    profile = {'profile': LaunchConfiguration('profile')}
    return LaunchDescription([
        DeclareLaunchArgument('profile', default_value='sim', description='car | sim'),
        DeclareLaunchArgument('model', default_value='', description="folder under models/ ('' = profile yaml)"),
        DeclareLaunchArgument('record', default_value='false', description='true: keep what the model saw and answered (log/)'),
        DeclareLaunchArgument('providers', default_value='', description="ONNX Runtime providers for drive_core ('' = profile yaml)"),
        DeclareLaunchArgument('fp16', default_value='', description="TensorRT half precision for drive_core ('' = profile yaml)"),
        *[DeclareLaunchArgument(name, default_value=default) for name, default in DRIVER_ARGUMENTS.items()],
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(folder, 'drivers.launch.py')),
                                 launch_arguments={**profile, **{name: LaunchConfiguration(name) for name in DRIVER_ARGUMENTS}}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(folder, 'drive.launch.py')),
                                 launch_arguments={**profile, 'model': LaunchConfiguration('model'),
                                                   'record': LaunchConfiguration('record'),
                                                   'providers': LaunchConfiguration('providers'),
                                                   'fp16': LaunchConfiguration('fp16')}.items()),
    ])
