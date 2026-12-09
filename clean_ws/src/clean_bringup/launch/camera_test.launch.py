"""Stand-alone camera test (stage 3). ./run_clean.sh <car|sim> camera [snapshot:=true]

car: camera_node opens the OAK-D Lite (no other process may hold it) and publishes the device MJPEG
     on /clean/debug/camera/compressed at 30 Hz.
sim: camera_node decodes /oak/rgb/image_raw/compressed (sim_oak) like drive_core will.
snapshot:=true writes one 640x360 PNG to $CLEAN_WS/log/camera_<profile>_<time>.png after 2 s
(compare the orientation with tools/bag_frame.py output of a team bag).
"""
import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    profile = LaunchConfiguration('profile').perform(context)
    if profile not in ('car', 'sim'):
        raise RuntimeError(f'profile:= must be car or sim, got {profile!r}')
    config = os.path.join(get_package_share_directory('clean_bringup'), 'config', f'{profile}.yaml')
    overrides = {}
    if LaunchConfiguration('snapshot').perform(context).strip().lower() == 'true':
        root = os.environ.get('CLEAN_WS', os.path.expanduser('~/clean_ws'))
        overrides['snapshot_path'] = os.path.join(root, 'log', f'camera_{profile}_{time.strftime("%Y%m%d_%H%M%S")}.png')
    orientation = LaunchConfiguration('orientation').perform(context).strip()
    if orientation:
        overrides['orientation'] = orientation
    return [Node(package='clean_drivers', executable='camera_node', name='camera_node', output='screen',
                 parameters=[config, overrides])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('profile', default_value='sim', description='car | sim'),
        DeclareLaunchArgument('snapshot', default_value='false', description='true: save one PNG after 2 s'),
        DeclareLaunchArgument('orientation', default_value='',
                              description="car: AUTO | NORMAL | ROTATE_180_DEG ... ('' = profile yaml)"),
        OpaqueFunction(function=_setup),
    ])
