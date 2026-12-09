"""Teaching drive in the simulation: the teacher drives the Unity car with ground truth, to make training data.

  ./run_clean.sh sim exec ros2 launch clean_bringup teach.launch.py

Starts sim_truth (Unity ground truth -> /sim/truth), sim_bev (Unity's view from above -> /sim/bev/compressed) and
teacher (/sim/truth -> /sim/teacher/decision, /ackermann_cmd).

  push_cm:=12 push_seed:=3    now and then the teacher sends the car up to 12 cm beside the line and back (default 0 = never)
  cruise:=0.95                speed on the plain lane [m/s] for this drive (default 0 = the value in sim.yaml)
The rest of the simulation must already run WITH motor commands and WITHOUT the dead-man (nobody holds it):

  tools/sim_start.sh arm:=true require_deadman:=false

Simulation only: none of these nodes exists on the car.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    sim_yaml = os.path.join(get_package_share_directory('clean_bringup'), 'config', 'sim.yaml')

    def number(name):
        return float(LaunchConfiguration(name).perform(context))

    this_drive = {'push_cm': number('push_cm'), 'push_seed': int(number('push_seed'))}
    # another Unity project than the one in sim.yaml (e.g. the Unity 6 copy): its map
    project = os.environ.get('CLEAN_UNITY_PROJECT')
    its_map = {'map_file': project + '/Logs/sim_map.json'} if project else {}
    if number('cruise') > 0.0:
        this_drive['cruise'] = number('cruise')
    return [
        Node(package='clean_sim', executable='sim_truth', name='sim_truth', output='screen', parameters=[sim_yaml, its_map]),
        Node(package='clean_sim', executable='sim_bev', name='sim_bev', output='screen', parameters=[sim_yaml]),
        Node(package='clean_sim', executable='teacher', name='teacher', output='screen', parameters=[sim_yaml, this_drive, its_map]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('push_cm', default_value='0.0'),
        DeclareLaunchArgument('push_seed', default_value='0'),
        DeclareLaunchArgument('cruise', default_value='0.0'),
        OpaqueFunction(function=nodes),
    ])
