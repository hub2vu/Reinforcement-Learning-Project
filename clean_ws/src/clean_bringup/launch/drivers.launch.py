"""Driver layer (stage 3). Started by ./run_clean.sh <car|sim> drivers [arg:=value ...]

profile:=car  sllidar_node (third_party) + vesc_driver_node (third_party) + joy_node + vesc_bridge
profile:=sim  vesc_bridge only (a bench without Unity)
              unity_car_model:=true adds the nodes of clean_sim that stand where the car's drivers stand:
              unity_vesc, sim_joystick, sim_lidar, sim_oak (Unity reaches them through tools/sim_up.sh receiver)

Arguments: arm:=false|true, max_speed_mps:=<m/s> (default: profile yaml), max_steer_deg:=<deg> (default: profile yaml;
the wheel angle at full servo, see docs/JETSON_PORTING.md 10), start_lidar / start_vesc /
start_joy:=true|false (car only; to test one driver at a time), unity_car_model:=true|false (sim only),
require_deadman:=true|false (false only in the simulation: teaching drives, see teach.launch.py).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _flag(context, name):
    value = LaunchConfiguration(name).perform(context).strip().lower()
    if value not in ('true', 'false'):
        raise RuntimeError(f'{name}:= must be true or false, got {value!r}')
    return value == 'true'


def _setup(context):
    profile = LaunchConfiguration('profile').perform(context)
    if profile not in ('car', 'sim'):
        raise RuntimeError(f'profile:= must be car or sim, got {profile!r}')
    config_dir = os.path.join(get_package_share_directory('clean_bringup'), 'config')
    profile_yaml = os.path.join(config_dir, f'{profile}.yaml')
    arm = _flag(context, 'arm')
    overrides = {'arm': arm}
    if not _flag(context, 'require_deadman'):
        if profile != 'sim':
            raise RuntimeError('require_deadman:=false is for the simulation only')
        overrides['require_deadman'] = False
    max_speed = LaunchConfiguration('max_speed_mps').perform(context).strip()
    if max_speed:
        overrides['max_speed_mps'] = float(max_speed)
    max_steer = LaunchConfiguration('max_steer_deg').perform(context).strip()
    if max_steer:
        overrides['max_steer_deg'] = float(max_steer)

    actions = [LogInfo(msg=f'[clean] drivers profile={profile} arm={str(arm).lower()}'
                           + (f' max_speed_mps={max_speed}' if max_speed else '')
                           + (f' max_steer_deg={max_steer}' if max_steer else ''))]
    if profile == 'car':
        if _flag(context, 'start_lidar'):
            actions.append(Node(package='sllidar_ros2', executable='sllidar_node', name='sllidar_node',
                                output='screen', parameters=[os.path.join(config_dir, 'car_sllidar.yaml')]))
        if _flag(context, 'start_vesc'):
            actions.append(Node(package='vesc_driver', executable='vesc_driver_node', name='vesc_driver_node',
                                output='screen', parameters=[os.path.join(config_dir, 'car_vesc_driver.yaml')]))
        if _flag(context, 'start_joy'):
            actions.append(Node(package='joy', executable='joy_node', name='joy_node', output='screen',
                                parameters=[profile_yaml]))
    if profile == 'sim' and _flag(context, 'unity_car_model'):
        # Unity owns the car's response to a duty ("Real car model"); this node only passes values through.
        actions.append(Node(package='clean_sim', executable='unity_vesc', name='unity_vesc', output='screen',
                            parameters=[profile_yaml]))
        # The simulated sensors: the layout, rate and delay of the car's joystick, LiDAR and camera topics.
        sensors_yaml = os.path.join(config_dir, 'sim_sensors.yaml')
        for name in ('sim_joystick', 'sim_lidar', 'sim_oak'):
            actions.append(Node(package='clean_sim', executable=name, name=name, output='screen',
                                parameters=[sensors_yaml]))
    # no log file of its own (its lines still go to the launch): a control loop must not wait on the disk
    actions.append(Node(package='clean_drivers', executable='vesc_bridge', name='vesc_bridge', output='screen',
                        parameters=[profile_yaml, overrides], ros_arguments=['--disable-external-lib-logs']))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('profile', default_value='sim', description='car | sim'),
        DeclareLaunchArgument('arm', default_value='false',
                              description='true: vesc_bridge publishes /commands/* (motor + servo)'),
        DeclareLaunchArgument('max_speed_mps', default_value='', description="'' = profile yaml"),
        DeclareLaunchArgument('max_steer_deg', default_value='', description="wheel angle at full servo; '' = profile yaml"),
        DeclareLaunchArgument('require_deadman', default_value='true',
                              description='sim only: false = drive without the dead-man (teaching drives)'),
        DeclareLaunchArgument('start_lidar', default_value='true', description='car: start sllidar_node'),
        DeclareLaunchArgument('start_vesc', default_value='true', description='car: start vesc_driver_node'),
        DeclareLaunchArgument('start_joy', default_value='true', description='car: start joy_node'),
        DeclareLaunchArgument('unity_car_model', default_value='false',
                              description='sim: start unity_vesc (Unity "Real car model") instead of the legacy sim_vesc'),
        OpaqueFunction(function=_setup),
    ])
